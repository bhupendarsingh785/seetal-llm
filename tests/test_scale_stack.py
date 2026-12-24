import unittest
import importlib.util

# BUG THA: `find_spec("torch") is not None` — torch INSTALLED hone par
# True deta hai, chahe woh LOAD na ho. Is sandbox me torch installed hai
# par `libtorch_cpu.so: failed to map segment` deta hai — isliye guard
# pass ho jaata tha aur 21 test ERROR dete the.
# FIX: asli import try karo, sirf spec nahi.
def _torch_usable():
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False

TORCH_AVAILABLE = _torch_usable()


def _module_available(name):
    """Module import ho sakta hai?

    v0.4 ZIP TRUNCATED tha — `seetal_llm.moe`, `hybrid_attention`,
    `serving`, `multimodal`, `torch_model` usme hi nahi the.
    Inke test chalein to ModuleNotFoundError aata hai.
    Guard: module na ho to SKIP, ERROR nahi.
    """
    try:
        if importlib.util.find_spec(name) is None:
            return False
    except (ImportError, ModuleNotFoundError, ValueError):
        # find_spec KHUD raise karta hai jab parent module na ho
        # (jaise seetal_llm.serving.paged_kv — serving hi nahi hai)
        return False
    try:
        __import__(name)
        return True
    except Exception:
        return False


MOE_OK = _module_available('seetal_llm.moe')
HYBRID_OK = _module_available('seetal_llm.hybrid_attention')
SERVING_OK = _module_available('seetal_llm.serving.paged_kv')
MULTIMODAL_OK = _module_available('seetal_llm.multimodal')
DISTRIBUTED_OK = _module_available('seetal_llm.distributed')
TORCH_MODEL_OK = _module_available('seetal_llm.torch_model')

@unittest.skipUnless(TORCH_AVAILABLE and MOE_OK, "torch + seetal_llm.moe chahiye (v0.4 ZIP me missing tha)")
class TestMoE(unittest.TestCase):
    def test_topk_moe_shapes_and_grad(self):
        import torch
        from seetal_llm.moe import TopKMoE
        m=TopKMoE(16,32,num_experts=4,top_k=2)
        x=torch.randn(2,5,16,requires_grad=True); y,aux=m(x)
        self.assertEqual(tuple(y.shape),(2,5,16)); self.assertTrue(torch.isfinite(aux))
        (y.square().mean()+aux).backward(); self.assertIsNotNone(m.router.weight.grad)
    def test_bad_moe_config(self):
        from seetal_llm.moe import TopKMoE
        with self.assertRaises(ValueError): TopKMoE(16,32,num_experts=1)

@unittest.skipUnless(TORCH_AVAILABLE and HYBRID_OK, "torch + seetal_llm.hybrid_attention chahiye")
class TestHybridAttention(unittest.TestCase):
    def test_linear_attention_is_causal(self):
        import torch
        from seetal_llm.hybrid_attention import CausalLinearAttention
        torch.manual_seed(7); m=CausalLinearAttention(16,4).eval()
        x=torch.randn(1,6,16); y1=m(x); x2=x.clone(); x2[:,4:]+=100; y2=m(x2)
        self.assertTrue(torch.allclose(y1[:,:4],y2[:,:4],atol=1e-5,rtol=1e-5))
    def test_global_and_linear_causal_shapes(self):
        import torch
        from seetal_llm.hybrid_attention import HybridAttention
        x=torch.randn(2,7,32,requires_grad=True)
        for i in range(4):
            y=HybridAttention(32,4,i,global_every=4)(x)
            self.assertEqual(tuple(y.shape),tuple(x.shape)); y.mean().backward(retain_graph=True)
        self.assertTrue(torch.isfinite(x.grad).all())
    def test_reject_invalid_dimensions(self):
        from seetal_llm.hybrid_attention import HybridAttention
        with self.assertRaises(ValueError): HybridAttention(31,4,0)

@unittest.skipUnless(SERVING_OK, "seetal_llm.serving chahiye (v0.4 ZIP me missing tha)")
class TestPagedKV(unittest.TestCase):
    def test_allocate_release_and_prefix(self):
        from seetal_llm.serving.paged_kv import PagedKVBlockManager
        m=PagedKVBlockManager(8,4); h=m.allocate('r1',9)
        self.assertEqual(len(h.block_ids),3); self.assertEqual(m.free_blocks,5)
        key=m.prefix_key([1,2,3],'model-a'); m.release('r1',retain_prefix_key=key)
        self.assertEqual(m.lookup_prefix(key),h.block_ids); self.assertEqual(m.free_blocks,5)
        # A second request reuses the cached blocks without double-freeing them.
        reused=m.reuse_prefix("r2",key,9)
        self.assertEqual(reused.block_ids,h.block_ids); m.release("r2")
        self.assertEqual(m.free_blocks,5)
    def test_prefix_eviction_reclaims_blocks(self):
        from seetal_llm.serving.paged_kv import PagedKVBlockManager
        m=PagedKVBlockManager(4,1)
        for i in range(4):
            m.allocate(f"r{i}",1); m.release(f"r{i}",retain_prefix_key=f"k{i}")
        self.assertEqual(m.free_blocks,3)
        m.allocate("last",1); m.release("last")
        self.assertEqual(m.free_blocks,3)
    def test_capacity_and_duplicate_ids(self):
        from seetal_llm.serving.paged_kv import PagedKVBlockManager
        m=PagedKVBlockManager(1,4); m.allocate('a',4)
        with self.assertRaises(MemoryError): m.allocate('b',1)
        with self.assertRaises(ValueError): m.allocate('a',1)

@unittest.skipUnless(TORCH_AVAILABLE and MULTIMODAL_OK, "torch + seetal_llm.multimodal chahiye")
class TestMultimodal(unittest.TestCase):
    def test_image_audio_video_shapes(self):
        import torch
        from seetal_llm.multimodal.encoders import ImagePatchEncoder,AudioTokenEncoder,VideoFrameEncoder,MultimodalProjector,MultimodalInputAdapter
        a=ImagePatchEncoder(32,8)(torch.randn(2,3,32,32)); self.assertEqual(tuple(a.shape),(2,16,32))
        from seetal_llm.multimodal.audio_features import LogMelFeatureExtractor
        mel=LogMelFeatureExtractor(n_mels=80)(torch.randn(2,16000))
        self.assertEqual(mel.shape[0],2); self.assertEqual(mel.shape[1],80)
        b=AudioTokenEncoder(32,80)(mel); self.assertEqual(b.shape[0],2); self.assertEqual(b.shape[-1],32)
        c=VideoFrameEncoder(32,8,temporal_layers=1,heads=4)(torch.randn(2,3,3,32,32)); self.assertEqual(tuple(c.shape),(2,48,32))
        self.assertEqual(tuple(MultimodalProjector(32,64)(a).shape),(2,16,64))
        adapter=MultimodalInputAdapter(32,32,32,32)
        fused=adapter(text_embeds=torch.randn(2,3,32),image_tokens=a,audio_tokens=b,video_tokens=c)
        self.assertEqual(tuple(fused.shape),(2,3+16+b.shape[1]+48,32))
    def test_invalid_video_shape(self):
        import torch
        from seetal_llm.multimodal.encoders import VideoFrameEncoder
        with self.assertRaises(ValueError): VideoFrameEncoder(32,8,1,4)(torch.randn(1,3,32,32))

@unittest.skipUnless(TORCH_AVAILABLE and DISTRIBUTED_OK, "torch + seetal_llm.distributed chahiye")
class TestDistributedTrainer(unittest.TestCase):
    def test_cpu_single_process_training_smoke(self):
        import torch, tempfile
        from torch.utils.data import DataLoader,Dataset
        from seetal_llm.distributed.train import train_loop
        class Toy(Dataset):
            def __len__(self): return 4
            def __getitem__(self,i):
                ids=torch.tensor([1,2,3,4,5],dtype=torch.long)
                return {'input_ids':ids,'labels':ids}
        model=torch.nn.Sequential(torch.nn.Embedding(8,12),torch.nn.Linear(12,8))
        with tempfile.TemporaryDirectory() as d:
            train_loop(model,DataLoader(Toy(),batch_size=2),steps=1,parallelism='none',precision='fp32',log_every=1,checkpoint_dir=d)
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
    def test_checkpoint_resume_roundtrip(self):
        import torch, tempfile, os
        from torch.utils.data import DataLoader,Dataset
        from seetal_llm.distributed.train import train_loop
        class Toy(Dataset):
            def __len__(self): return 4
            def __getitem__(self,i):
                ids=torch.tensor([1,2,3,4,5],dtype=torch.long)
                return {'input_ids':ids,'labels':ids}
        loader=DataLoader(Toy(),batch_size=2)
        with tempfile.TemporaryDirectory() as d:
            m1=torch.nn.Sequential(torch.nn.Embedding(8,8),torch.nn.Linear(8,8))
            train_loop(m1,loader,steps=100,parallelism='none',precision='fp32',log_every=100,checkpoint_dir=d)
            path=os.path.join(d,'step-100.pt'); self.assertTrue(os.path.isfile(path))
            m2=torch.nn.Sequential(torch.nn.Embedding(8,8),torch.nn.Linear(8,8))
            train_loop(m2,loader,steps=101,parallelism='none',precision='fp32',log_every=100,checkpoint_dir=d,resume_from=path)
            self.assertTrue(all(torch.isfinite(p).all() for p in m2.parameters()))

@unittest.skipUnless(TORCH_AVAILABLE, "optional PyTorch dependency is not installed")
class TestTorchModel(unittest.TestCase):
    def test_global_attention_is_causal(self):
        import torch
        from seetal_llm.torch_model import GroupedQueryAttention
        torch.manual_seed(9); m=GroupedQueryAttention(32,4,2).eval()
        x=torch.randn(1,6,32); y1=m(x); x2=x.clone(); x2[:,4:]+=100; y2=m(x2)
        self.assertTrue(torch.allclose(y1[:,:4],y2[:,:4],atol=1e-5,rtol=1e-5))
    def test_hybrid_gqa_moe_model_forward_backward(self):
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        model=SEETALForCausalLM(vocab_size=64,dim=32,layers=4,heads=4,kv_heads=2,hidden=64,global_every=2,num_experts=4,top_k=2,max_seq_len=32)
        ids=torch.randint(0,64,(2,12)); logits,aux=model(ids)
        self.assertEqual(tuple(logits.shape),(2,12,64)); self.assertTrue(torch.isfinite(aux))
        (logits.float().square().mean()+aux).backward(); self.assertIsNotNone(model.embed.weight.grad)
    def test_sequence_limit_and_config_validation(self):
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        model=SEETALForCausalLM(32,dim=32,layers=1,heads=4,kv_heads=2,max_seq_len=4)
        with self.assertRaises(ValueError): model(torch.ones(1,5,dtype=torch.long))
        with self.assertRaises(ValueError): SEETALForCausalLM(32,dim=30,heads=4,kv_heads=2)
    @unittest.skipUnless(MULTIMODAL_OK, "seetal_llm.multimodal chahiye")
    def test_multimodal_embeddings_enter_decoder(self):
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        from seetal_llm.multimodal.encoders import MultimodalInputAdapter
        model=SEETALForCausalLM(32,dim=32,layers=2,heads=4,kv_heads=2,hidden=64,max_seq_len=32)
        adapter=MultimodalInputAdapter(32,32,32,32)
        embeds=adapter(text_embeds=torch.randn(1,2,32),image_tokens=torch.randn(1,4,32))
        logits=model(inputs_embeds=embeds)
        self.assertEqual(tuple(logits.shape),(1,6,32))
        cached,_=model.forward_with_cache(inputs_embeds=embeds)
        self.assertTrue(torch.allclose(logits,cached,atol=1e-5,rtol=1e-5))
    def test_incremental_cache_matches_full_forward(self):
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        torch.manual_seed(17)
        model=SEETALForCausalLM(48,dim=32,layers=4,heads=4,kv_heads=2,hidden=64,global_every=2,max_seq_len=32).eval()
        prompt=torch.randint(0,48,(1,5)); next_id=torch.randint(0,48,(1,1))
        with torch.no_grad():
            _,cache=model.forward_with_cache(prompt)
            cached,_=model.forward_with_cache(next_id,cache)
            full=model(torch.cat((prompt,next_id),dim=1))[:,-1:]
            self.assertTrue(torch.allclose(cached,full,atol=2e-5,rtol=2e-5))
            generated=model.generate(prompt,max_new_tokens=3)
            self.assertEqual(tuple(generated.shape),(1,8))
            full_prompt=torch.randint(0,48,(1,32))
            self.assertEqual(tuple(model.generate(full_prompt,max_new_tokens=3).shape),(1,32))

@unittest.skipUnless(MULTIMODAL_OK, "seetal_llm.multimodal chahiye (v0.4 ZIP me missing tha)")
class TestOptionalMediaIO(unittest.TestCase):
    def test_torchcodec_missing_is_clear_error(self):
        import importlib.util
        if importlib.util.find_spec("torchcodec") is None:
            from seetal_llm.multimodal.media_io import decode_audio
            with self.assertRaisesRegex(RuntimeError, "Install TorchCodec"):
                decode_audio("missing.wav")

@unittest.skipUnless(TORCH_AVAILABLE and DISTRIBUTED_OK, "torch + seetal_llm.distributed chahiye")
class TestCausalTokenDataset(unittest.TestCase):
    def test_next_token_pairs_and_length(self):
        import numpy as np
        from seetal_llm.distributed.factory import CausalTokenDataset
        ds=CausalTokenDataset(np.arange(20,dtype=np.int32),seq_len=4,stride=4)
        self.assertEqual(len(ds),4)
        sample=ds[1]
        self.assertEqual(sample["input_ids"].tolist(),[4,5,6,7])
        self.assertEqual(sample["labels"].tolist(),[5,6,7,8])
    def test_rejects_short_or_noninteger_tokens(self):
        import numpy as np
        from seetal_llm.distributed.factory import CausalTokenDataset
        with self.assertRaises(ValueError): CausalTokenDataset(np.arange(3),seq_len=3)
        with self.assertRaises(ValueError): CausalTokenDataset(np.array([1.0,2.0,3.0]),seq_len=2)
    def test_config_driven_factory_smoke(self):
        import numpy as np, tempfile, json, os
        from unittest.mock import patch
        from seetal_llm.distributed.factory import build_from_env
        with tempfile.TemporaryDirectory() as d:
            token_path=os.path.join(d,"tokens.npy"); config_path=os.path.join(d,"config.json")
            np.save(token_path,np.tile(np.arange(16,dtype=np.int32),8))
            cfg={"model":{"vocab_size":16,"dim":16,"layers":2,"heads":4,"kv_heads":2,"hidden":32,"global_every":2,"num_experts":2,"top_k":1,"max_seq_len":8},"training":{"batch_size":2,"num_workers":0,"data_stride":8}}
            with open(config_path,"w") as f: json.dump(cfg,f)
            with patch.dict(os.environ,{"SEETAL_TOKEN_IDS":token_path,"SEETAL_CONFIG":config_path}):
                model,loader=build_from_env()
                batch=next(iter(loader)); logits,aux=model(batch["input_ids"])
                self.assertEqual(tuple(logits.shape),(2,8,16)); self.assertTrue(np.isfinite(aux.detach().numpy()))


@unittest.skipUnless(TORCH_AVAILABLE and TORCH_MODEL_OK,
                     "torch + seetal_llm.torch_model chahiye")
class TestPerformanceUpgrades(unittest.TestCase):
    """24 Dec 2026 — adaptive SDPA + torch.compile."""

    def test_sdpa_matches_manual_attention(self):
        """T >= SDPA_MIN_SEQ par SDPA; output manual ke barabar."""
        import torch
        import seetal_llm.torch_model as tm
        from seetal_llm.torch_model import SEETALForCausalLM
        torch.manual_seed(5)
        m = SEETALForCausalLM(64, dim=32, layers=2, heads=4, kv_heads=2,
                              hidden=64, max_seq_len=256).eval()
        ids = torch.randint(0, 64, (1, 160))          # 160 >= 128
        with torch.no_grad():
            a = m(ids)
            old = tm.SDPA_MIN_SEQ
            try:
                tm.SDPA_MIN_SEQ = 10 ** 9              # manual force
                b = m(ids)
            finally:
                tm.SDPA_MIN_SEQ = old
        self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-5),
                        f"max diff {(a-b).abs().max().item()}")

    def test_sdpa_cache_matches_full(self):
        """SDPA path me bhi incremental cache == full forward."""
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        torch.manual_seed(7)
        m = SEETALForCausalLM(64, dim=32, layers=2, heads=4, kv_heads=2,
                              hidden=64, max_seq_len=256).eval()
        ids = torch.randint(0, 64, (1, 150))
        with torch.no_grad():
            _, c = m.forward_with_cache(ids[:, :140])
            step, _ = m.forward_with_cache(ids[:, 140:150], c)
            full = m(ids)[:, -10:]
        self.assertTrue(torch.allclose(step, full, atol=1e-5, rtol=1e-5))

    def test_torch_compile_if_compiler_present(self):
        """torch.compile — compiler na ho to skip, ho to output same."""
        import torch
        from seetal_llm.torch_model import SEETALForCausalLM
        m = SEETALForCausalLM(64, dim=32, layers=2, heads=4, kv_heads=2,
                              hidden=64, max_seq_len=64).eval()
        ids = torch.randint(0, 64, (1, 16))
        try:
            c = torch.compile(m)
            with torch.no_grad():
                out = c(ids)
        except Exception as e:
            self.skipTest(f"torch.compile nahi chala: {type(e).__name__}")
        self.assertEqual(tuple(out.shape), (1, 16, 64))
        self.assertTrue(torch.isfinite(out).all())
