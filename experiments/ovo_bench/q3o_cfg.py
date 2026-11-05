
import json, urllib.request
u = "https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/main/config.json"
c = json.load(urllib.request.urlopen(u, timeout=30))
th = c.get("thinker_config", {}); tc = th.get("text_config", {}); vc = th.get("vision_config", {}); ac = th.get("audio_config", {})
keys = ["num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads","head_dim","num_experts","num_experts_per_tok","max_position_embeddings","sliding_window","use_sliding_window","layer_types","rope_scaling"]
print("architectures", c.get("architectures"))
print({k: tc.get(k) for k in keys})
print("vision", {k: vc.get(k) for k in ["depth","hidden_size","patch_size","spatial_merge_size","temporal_patch_size","out_hidden_size","deepstack_visual_indexes"]})
print("audio", {k: ac.get(k) for k in ["num_mel_bins","encoder_layers","d_model","n_window","output_dim","downsample_times","max_source_positions"]})
print("thinker keys", sorted(th.keys())[:40])
print("talker present", "talker_config" in c, "enable_audio_output", c.get("enable_audio_output"))
api = json.load(urllib.request.urlopen("https://huggingface.co/api/models/Qwen/Qwen3-Omni-30B-A3B-Instruct?blobs=true", timeout=30))
tot = sum(s.get("size", 0) or 0 for s in api.get("siblings", [])); print("repo size GB %.1f" % (tot / 1e9), "files", len(api.get("siblings", [])))

