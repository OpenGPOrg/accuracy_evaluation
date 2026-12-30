// Standalone diagnostic exporter for OpenGP Single-Node (uses production GPU/CPU path).
// Completely separate binary from llama_eval_exporter (zero GGML symbol collision).

#include "eval_io.h"
#include "perception/perception_pipeline.h"
#include "reasoner/diagnostics.h"
#include "reasoner/reasoner_engine.h"
#include "responder/responder_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char * prog) {
    std::cout << "Usage: " << prog << " --model <model.gguf> --cases <cases.jsonl> --out-dir <dir> [options]\n"
              << "  --mode tokenize|forced_tokens|generate|vocab_hash (default: forced_tokens)\n"
              << "  --suite <name>          Override suite subdirectory name\n"
              << "  --tensors <csv>         Tensors to export: embedding,block_0,...,final_norm,logits\n"
              << "  --device auto|gpu|cpu   Reasoning device preference (default: auto)\n"
              << "  --lm-head auto|gpu|cpu  LM head placement (default: auto)\n"
              << "  --gpu-id <id>           GPU device index (default: -1)\n"
              << "  --ctx-size <N>          Context window (default: 4096)\n"
              << "  --kv-dtype <type>       f16|f32|q8_0|q4_0 (default: f16)\n"
              << "  --threads <N>           CPU threads (default: 0 = auto)\n"
              << "  --no-think              Set enable_thinking=false for chat template rendering\n"
              << "  --add-bos               Add BOS token when tokenizing raw text\n"
              << "  --verify-argmax-parity  Cross-check LmHead::project() argmax vs project_argmax()\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string cases_path;
    std::string out_dir;
    std::string mode = "forced_tokens";
    std::string suite_override;
    std::string tensors_csv = "logits";
    std::string device_str  = "auto";
    std::string lm_head_str = "auto";
    std::string kv_dtype    = "f16";
    int         gpu_id      = -1;
    int         n_threads   = 0;
    size_t      ctx_size    = 4096;
    bool        enable_thinking = true;
    bool        add_bos         = false;
    bool        verify_argmax   = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char * f) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << f << "\n"; std::exit(1); }
            return argv[++i];
        };
        if      (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--model")        model_path      = need("--model");
        else if (arg == "--cases")        cases_path      = need("--cases");
        else if (arg == "--out-dir")      out_dir         = need("--out-dir");
        else if (arg == "--mode")         mode            = need("--mode");
        else if (arg == "--suite")        suite_override  = need("--suite");
        else if (arg == "--tensors")      tensors_csv     = need("--tensors");
        else if (arg == "--device")       device_str      = need("--device");
        else if (arg == "--lm-head")      lm_head_str     = need("--lm-head");
        else if (arg == "--gpu-id")       gpu_id          = std::atoi(need("--gpu-id").c_str());
        else if (arg == "--ctx-size")     ctx_size        = static_cast<size_t>(std::atoll(need("--ctx-size").c_str()));
        else if (arg == "--kv-dtype")     kv_dtype        = need("--kv-dtype");
        else if (arg == "--threads")      n_threads       = std::atoi(need("--threads").c_str());
        else if (arg == "--no-think")     enable_thinking = false;
        else if (arg == "--add-bos")      add_bos         = true;
        else if (arg == "--verify-argmax-parity") verify_argmax = true;
        else { std::cerr << "Unknown option: " << arg << "\n"; return 1; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    opengp::perception::PerceptionPipeline perception;
    if (!perception.initialize(model_path)) {
        std::cerr << "[-] OpenGP PerceptionPipeline initialization failed\n";
        return 1;
    }

    const auto & tcfg = perception.get_config();
    const std::string vocab_sha = eval_native::compute_vocab_sha256(
        perception.get_bpe_engine().vocab_tokens(), tcfg.bos_token_id, tcfg.eos_token_id);

    if (mode == "vocab_hash") {
        std::cout << "{\"vocab_sha256\":\"" << vocab_sha
                  << "\",\"n_vocab\":" << perception.get_bpe_engine().vocab_tokens().size()
                  << ",\"bos_id\":" << tcfg.bos_token_id
                  << ",\"eos_id\":" << tcfg.eos_token_id << "}\n";
        return 0;
    }

    if (cases_path.empty() || out_dir.empty()) {
        std::cerr << "[-] --cases and --out-dir are required for mode=" << mode << "\n";
        return 1;
    }

    std::vector<eval_native::EvalCase> cases;
    std::string err;
    if (!eval_native::load_cases_jsonl(cases_path, cases, err)) {
        std::cerr << "[-] Failed to load cases: " << err << "\n";
        return 1;
    }
    eval_native::ensure_directory(out_dir);

    // -------------------------------------------------------------------------
    // MODE: tokenize
    // -------------------------------------------------------------------------
    if (mode == "tokenize") {
        std::ofstream jf(out_dir + "/tokenization.jsonl", std::ios::trunc);
        if (!jf) {
            std::cerr << "[-] Failed to open output tokenization.jsonl\n";
            return 1;
        }
        for (const auto & c : cases) {
            std::string rendered;
            std::vector<int32_t> toks;
            if (!c.messages.empty()) {
                std::vector<opengp::perception::ChatMessage> msgs;
                for (const auto & m : c.messages) msgs.push_back({ m.role, m.content });
                rendered = perception.format_messages(msgs, enable_thinking);
                opengp::perception::PerceptionOutput p_out;
                perception.process_messages(msgs, p_out, enable_thinking);
                toks = std::move(p_out.token_ids);
            } else {
                rendered = c.text;
                perception.tokenize_raw(rendered, toks, add_bos);
            }
            jf << "{\"id\":\"" << eval_native::json_escape(c.id)
               << "\",\"vocab_sha256\":\"" << vocab_sha
               << "\",\"rendered_prompt\":\"" << eval_native::json_escape(rendered)
               << "\",\"token_ids\":[";
            for (size_t i = 0; i < toks.size(); ++i) { if (i) jf << ","; jf << toks[i]; }
            jf << "]}\n";
        }
        std::cout << "[opengp_eval_exporter] Tokenized " << cases.size() << " case(s) -> " << out_dir << "/tokenization.jsonl\n";
        return 0;
    }

    // -------------------------------------------------------------------------
    // Initialize ReasoningEngine + RespondingEngine (production path!)
    // -------------------------------------------------------------------------
    opengp::reasoner::ReasoningOptions r_opts;
    r_opts.ctx_size      = ctx_size;
    r_opts.gpu_device_id = gpu_id;
    r_opts.n_threads     = n_threads;
    if      (device_str == "gpu") r_opts.device = opengp::reasoner::DevicePreference::GPU;
    else if (device_str == "cpu") r_opts.device = opengp::reasoner::DevicePreference::CPU;
    else                          r_opts.device = opengp::reasoner::DevicePreference::AUTO;

    if      (kv_dtype == "f32" || kv_dtype == "fp32") r_opts.kv_precision = opengp::reasoner::KVPrecision::F32;
    else if (kv_dtype == "q8_0")                      r_opts.kv_precision = opengp::reasoner::KVPrecision::Q8_0;
    else if (kv_dtype == "q4_0")                      r_opts.kv_precision = opengp::reasoner::KVPrecision::Q4_0;
    else                                              r_opts.kv_precision = opengp::reasoner::KVPrecision::F16;

    opengp::reasoner::ReasoningEngine reasoning;
    if (!reasoning.initialize(model_path, r_opts)) {
        std::cerr << "[-] OpenGP ReasoningEngine initialization failed\n";
        return 1;
    }

    opengp::responder::RespondingOptions p3_opts;
    p3_opts.gpu_device_id      = gpu_id;
    p3_opts.n_threads          = n_threads;
    p3_opts.shared_gpu_backend = reasoning.get_gpu_backend();
    p3_opts.shared_gpu_label   = reasoning.get_backend_name();
    p3_opts.shared_is_igpu     = reasoning.is_igpu_active();
    if      (lm_head_str == "gpu") p3_opts.lm_head_device = opengp::responder::LmHeadDevice::GPU;
    else if (lm_head_str == "cpu") p3_opts.lm_head_device = opengp::responder::LmHeadDevice::CPU;
    else if (r_opts.device == opengp::reasoner::DevicePreference::CPU)
        p3_opts.lm_head_device = opengp::responder::LmHeadDevice::CPU;
    else
        p3_opts.lm_head_device = opengp::responder::LmHeadDevice::AUTO;
    p3_opts.sampler.temperature    = 0.0f;
    p3_opts.sampler.repeat_penalty = 1.0f;

    opengp::responder::RespondingEngine responding;
    if (!responding.initialize(model_path, perception, p3_opts)) {
        std::cerr << "[-] OpenGP RespondingEngine initialization failed\n";
        return 1;
    }

    const std::string gguf_sha   = eval_native::sha256_file(model_path);
    const size_t      vocab_size = responding.get_lm_head().get_vocab_size();
    const size_t      d_model    = static_cast<size_t>(reasoning.get_config().d_model);

    std::vector<std::string> req_tensors = eval_native::split_csv(tensors_csv);
    auto wants_tensor = [&](const std::string & name) {
        return std::find(req_tensors.begin(), req_tensors.end(), name) != req_tensors.end();
    };
    std::vector<int> req_layers;
    for (const auto & t : req_tensors) {
        if (t.rfind("block_", 0) == 0) req_layers.push_back(std::atoi(t.c_str() + 6));
    }

    uint64_t argmax_checked = 0;
    uint64_t argmax_mismatches = 0;

    // -------------------------------------------------------------------------
    // MODE: forced_tokens
    // -------------------------------------------------------------------------
    if (mode == "forced_tokens") {
        const bool save_logits = wants_tensor("logits");
        for (const auto & c : cases) {
            if (c.ids.size() < 2 || c.positions.empty()) {
                std::cerr << "[-] Skipping invalid forced_tokens case: " << c.id << "\n";
                continue;
            }
            if (!c.vocab_sha256.empty() && c.vocab_sha256 != vocab_sha) {
                std::cerr << "[-] vocab_sha256 mismatch on case " << c.id << "\n";
                return 1;
            }

            reasoning.reset_kv_cache();
            responding.reset();

            std::vector<float> H_0;
            if (!perception.embed_tokens(c.ids, H_0)) {
                std::cerr << "[-] embed_tokens failed on case " << c.id << "\n";
                return 1;
            }
            std::vector<int32_t> pos_ids(c.ids.size());
            for (size_t i = 0; i < c.ids.size(); ++i) pos_ids[i] = static_cast<int32_t>(i);

            opengp::reasoner::DiagnosticCaptureRequest dreq;
            opengp::reasoner::DiagnosticCaptureResult  dres;
            dreq.global_layers      = req_layers;
            dreq.capture_final_norm = wants_tensor("final_norm");
            for (int32_t p : c.positions) dreq.batch_positions.push_back(static_cast<size_t>(p));
            dreq.enabled = !req_layers.empty() || dreq.capture_final_norm;
            if (dreq.enabled) reasoning.set_diagnostic_capture(&dreq, &dres);

            opengp::reasoner::ReasoningOutput r_out;
            const bool ok = reasoning.forward(H_0.data(), pos_ids.data(), c.ids.size(), r_out);
            reasoning.set_diagnostic_capture(nullptr, nullptr);
            if (!ok) {
                std::cerr << "[-] ReasoningEngine::forward failed on case " << c.id << "\n";
                return 1;
            }

            const size_t n_pos = c.positions.size();
            std::vector<double> target_logprobs(n_pos, 0.0);
            std::vector<float>  all_logits;
            if (save_logits) all_logits.resize(n_pos * vocab_size);
            std::vector<float>  row_logits;

            for (size_t idx = 0; idx < n_pos; ++idx) {
                const int32_t p = c.positions[idx];
                const float * h_ptr = r_out.H_L.data() + static_cast<size_t>(p) * d_model;
                if (verify_argmax) {
                    int32_t proj_id = -1, dev_id = -1;
                    bool match = responding.verify_argmax_parity(h_ptr, proj_id, dev_id, &row_logits);
                    ++argmax_checked;
                    if (!match) {
                        ++argmax_mismatches;
                        std::cerr << "[!] Argmax parity mismatch on " << c.id << " pos=" << p
                                  << " project=" << proj_id << " device_argmax=" << dev_id << "\n";
                    }
                } else {
                    if (!responding.project_logits(h_ptr, row_logits)) {
                        std::cerr << "[-] project_logits failed on case " << c.id << "\n";
                        return 1;
                    }
                }
                target_logprobs[idx] = eval_native::compute_target_logprob_f64(
                    row_logits.data(), vocab_size, c.ids[static_cast<size_t>(p) + 1]);
                if (save_logits) {
                    std::memcpy(all_logits.data() + idx * vocab_size, row_logits.data(), vocab_size * sizeof(float));
                }
            }

            eval_native::NpzWriter npz;
            npz.add_i32("ids", c.ids.data(), { c.ids.size() });
            npz.add_i32("positions", c.positions.data(), { n_pos });
            npz.add_utf32_scalar("vocab_sha256", vocab_sha);
            npz.add_f64("target_logprobs", target_logprobs.data(), { n_pos });

            if (wants_tensor("embedding")) {
                std::vector<float> emb(n_pos * d_model);
                for (size_t idx = 0; idx < n_pos; ++idx) {
                    std::memcpy(emb.data() + idx * d_model,
                                H_0.data() + static_cast<size_t>(c.positions[idx]) * d_model,
                                d_model * sizeof(float));
                }
                npz.add_f32("embedding", emb.data(), { n_pos, d_model });
            }
            if (wants_tensor("final_norm")) {
                std::vector<float> fn(n_pos * d_model);
                for (size_t idx = 0; idx < n_pos; ++idx) {
                    std::memcpy(fn.data() + idx * d_model,
                                r_out.H_L.data() + static_cast<size_t>(c.positions[idx]) * d_model,
                                d_model * sizeof(float));
                }
                npz.add_f32("final_norm", fn.data(), { n_pos, d_model });
            }
            for (const auto & kv : dres.layer_outputs) {
                if (kv.second.size() == n_pos * d_model) {
                    npz.add_f32("block_" + std::to_string(kv.first), kv.second.data(), { n_pos, d_model });
                } else {
                    std::cerr << "[!] Warning: block_" << kv.first << " captured "
                              << kv.second.size() << " floats (expected " << (n_pos * d_model) << ")\n";
                }
            }
            if (save_logits) {
                npz.add_f32("logits", all_logits.data(), { n_pos, vocab_size });
            }

            const std::string suite_dir = suite_override.empty() ? c.suite : suite_override;
            const std::string out_path  = out_dir + "/" + suite_dir + "/" + c.id + ".npz";
            if (!npz.save(out_path)) {
                std::cerr << "[-] Failed to write " << out_path << "\n";
                return 1;
            }
            std::cout << "[opengp_eval_exporter] " << suite_dir << "/" << c.id
                      << " (" << c.ids.size() << " tok, " << n_pos << " pos) -> " << out_path << "\n";
        }
    } else if (mode == "generate") {
        std::ofstream jf(out_dir + "/generated.jsonl", std::ios::trunc);
        std::vector<float> next_emb(d_model);
        for (const auto & c : cases) {
            if (c.ids.empty()) continue;
            reasoning.reset_kv_cache();
            responding.reset();
            std::vector<float> H_0;
            if (!perception.embed_tokens(c.ids, H_0)) continue;
            std::vector<int32_t> pos_ids(c.ids.size());
            for (size_t i = 0; i < c.ids.size(); ++i) pos_ids[i] = static_cast<int32_t>(i);
            opengp::reasoner::ReasoningOutput r_out;
            if (!reasoning.forward(H_0.data(), pos_ids.data(), c.ids.size(), r_out)) continue;

            std::vector<int32_t> recent = c.ids;
            std::vector<int32_t> gen_ids;
            const float * h_last = r_out.H_L.data() + (r_out.n_tokens - 1) * d_model;
            opengp::reasoner::ReasoningOutput step_out;
            for (int step = 0; step < c.max_tokens && reasoning.get_kv_cache().get_n_past() < reasoning.get_ctx_size(); ++step) {
                int32_t tid = responding.sample_next(h_last, recent);
                if (tid < 0 || responding.is_stop_token(tid)) break;
                gen_ids.push_back(tid);
                recent.push_back(tid);
                if (!perception.embed_token(tid, next_emb.data())) break;
                int32_t np = static_cast<int32_t>(reasoning.get_kv_cache().get_n_past());
                if (!reasoning.forward(next_emb.data(), &np, 1, step_out)) break;
                h_last = step_out.H_L.data();
            }
            jf << "{\"id\":\"" << eval_native::json_escape(c.id) << "\",\"generated_ids\":[";
            for (size_t i = 0; i < gen_ids.size(); ++i) { if (i) jf << ","; jf << gen_ids[i]; }
            jf << "],\"vocab_sha256\":\"" << vocab_sha << "\"}\n";
        }
    }

    // Write trace_manifest.json
    {
        std::ofstream mf(out_dir + "/trace_manifest.json", std::ios::trunc);
        mf << "{\n"
           << "  \"engine\": \"opengp_single_node\",\n"
           << "  \"mode\": \"" << eval_native::json_escape(mode) << "\",\n"
           << "  \"model_path\": \"" << eval_native::json_escape(model_path) << "\",\n"
           << "  \"gguf_sha256\": \"" << gguf_sha << "\",\n"
           << "  \"vocab_sha256\": \"" << vocab_sha << "\",\n"
           << "  \"backend\": \"" << eval_native::json_escape(reasoning.get_backend_name()) << "\",\n"
           << "  \"lm_head_backend\": \"" << eval_native::json_escape(responding.get_lm_head().get_backend_name()) << "\",\n"
           << "  \"ctx_size\": " << reasoning.get_ctx_size() << ",\n"
           << "  \"kv_dtype\": \"" << eval_native::json_escape(kv_dtype) << "\",\n"
           << "  \"flash_attn\": " << (reasoning.is_flash_attn_active() ? "true" : "false") << ",\n"
           << "  \"swiglu_fused\": " << (reasoning.is_swiglu_fused_active() ? "true" : "false") << ",\n"
           << "  \"argmax_checked\": " << argmax_checked << ",\n"
           << "  \"argmax_mismatches\": " << argmax_mismatches << "\n"
           << "}\n";
    }

    if (verify_argmax && argmax_mismatches > 0) {
        std::cerr << "[-] Argmax parity check FAILED (" << argmax_mismatches << "/" << argmax_checked << " mismatches)\n";
        return 2;
    }
    return 0;
}
