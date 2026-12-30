// Standalone diagnostic exporter for strictly UNMODIFIED llama.cpp.
// Links against others/llama_cpp/build/bin/libllama.so (+ libllama-common.so).

#include "eval_io.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#ifdef EVAL_HAS_LLAMA_COMMON
#include "chat.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct CaptureState {
    std::set<std::string>                wanted_graph_names; // e.g. "inp_embd", "l_out-0", "result_norm"
    std::map<std::string, std::string>   graph_to_export;    // graph tensor name -> NPZ key
    std::vector<size_t>                  chunk_local_pos;    // indices inside current chunk to keep
    size_t                               n_chunk_tokens = 0;
    size_t                               d_model        = 0;
    std::map<std::string, std::vector<float>> captured;      // NPZ key -> concatenated [N_pos * d_model]
    std::vector<uint8_t>                 scratch_bytes;
};

bool eval_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<CaptureState *>(user_data);
    if (!st || st->wanted_graph_names.empty() || !t) return true;

    const std::string tname = t->name;
    auto it = st->graph_to_export.find(tname);
    if (it == st->graph_to_export.end()) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }

    const int64_t ne0 = t->ne[0]; // d_model
    const int64_t ne1 = t->ne[1]; // n_tokens or n_outputs
    if (ne0 <= 0 || ne1 <= 0 || static_cast<size_t>(ne0) != st->d_model) {
        return true;
    }

    const size_t nbytes = ggml_nbytes(t);
    const bool is_host  = ggml_backend_buffer_is_host(t->buffer);
    const uint8_t * raw = nullptr;
    if (is_host && t->data) {
        raw = static_cast<const uint8_t *>(t->data);
    } else {
        st->scratch_bytes.resize(nbytes);
        ggml_backend_tensor_get(t, st->scratch_bytes.data(), 0, nbytes);
        raw = st->scratch_bytes.data();
    }

    auto read_row = [&](int64_t r, std::vector<float> & dst) {
        const size_t old_sz = dst.size();
        dst.resize(old_sz + st->d_model);
        float * out = dst.data() + old_sz;
        const uint8_t * row_ptr = raw + static_cast<size_t>(r) * t->nb[1];
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out, row_ptr, st->d_model * sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(row_ptr), out, ne0);
        } else if (t->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(row_ptr), out, ne0);
        }
    };

    auto & dst = st->captured[it->second];
    // llama.cpp slices both the last layer (l_out-{N-1}) and result_norm by inp_out_ids
    // so ne1 == chunk_local_pos.size() when chunk_local_pos.size() < n_chunk_tokens.
    if (static_cast<size_t>(ne1) == st->chunk_local_pos.size() &&
        static_cast<size_t>(ne1) < st->n_chunk_tokens) {
        for (int64_t r = 0; r < ne1; ++r) {
            read_row(r, dst);
        }
    } else {
        for (size_t local_idx : st->chunk_local_pos) {
            if (static_cast<int64_t>(local_idx) < ne1) {
                read_row(static_cast<int64_t>(local_idx), dst);
            }
        }
    }
    return true;
}

ggml_type parse_kv_type(const std::string & s) {
    if (s == "f32" || s == "fp32") return GGML_TYPE_F32;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_F16;
}

void print_usage(const char * prog) {
    std::cout << "Usage: " << prog << " --model <model.gguf> --cases <cases.jsonl> --out-dir <dir> [options]\n"
              << "  --mode tokenize|forced_tokens|generate|vocab_hash (default: forced_tokens)\n"
              << "  --suite <name>          Override suite subdirectory name\n"
              << "  --tensors <csv>         Tensors to export: embedding,block_0,...,final_norm,logits\n"
              << "  --ctx-size <N>          Context window (default: 4096)\n"
              << "  --batch-size <N>        Batch/ubatch chunk size (default: 512)\n"
              << "  --n-gpu-layers <N>      GPU offload layers (default: 99; 0 for CPU)\n"
              << "  --kv-dtype <type>       f16|f32|q8_0|q4_0 (default: f16)\n"
              << "  --threads <N>           CPU threads (default: 4)\n"
              << "  --no-think              Set enable_thinking=false for chat template rendering\n"
              << "  --add-bos               Add BOS token when tokenizing raw text\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string cases_path;
    std::string out_dir;
    std::string mode = "forced_tokens";
    std::string suite_override;
    std::string tensors_csv = "logits";
    int         ctx_size     = 4096;
    int         batch_size   = 512;
    int         n_gpu_layers = 99;
    int         n_threads    = 4;
    std::string kv_dtype_str = "f16";
    bool        enable_thinking = true;
    bool        add_bos         = false;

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
        else if (arg == "--ctx-size")     ctx_size        = std::atoi(need("--ctx-size").c_str());
        else if (arg == "--batch-size")   batch_size      = std::atoi(need("--batch-size").c_str());
        else if (arg == "--n-gpu-layers") n_gpu_layers    = std::atoi(need("--n-gpu-layers").c_str());
        else if (arg == "--kv-dtype")     kv_dtype_str    = need("--kv-dtype");
        else if (arg == "--threads")      n_threads       = std::atoi(need("--threads").c_str());
        else if (arg == "--no-think")     enable_thinking = false;
        else if (arg == "--add-bos")      add_bos         = true;
        else { std::cerr << "Unknown option: " << arg << "\n"; return 1; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = (mode == "tokenize" || mode == "vocab_hash") ? 0 : n_gpu_layers;
    mparams.vocab_only         = (mode == "tokenize" || mode == "vocab_hash");

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "[-] Failed to load GGUF model: " << model_path << "\n";
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);
    const int32_t bos_id      = llama_vocab_bos(vocab);
    const int32_t eos_id      = llama_vocab_eos(vocab);

    std::vector<std::string> vocab_pieces(static_cast<size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        const char * txt = llama_vocab_get_text(vocab, i);
        vocab_pieces[static_cast<size_t>(i)] = txt ? std::string(txt) : std::string();
    }
    const std::string vocab_sha = eval_native::compute_vocab_sha256(vocab_pieces, bos_id, eos_id);

    if (mode == "vocab_hash") {
        std::cout << "{\"vocab_sha256\":\"" << vocab_sha
                  << "\",\"n_vocab\":" << n_vocab
                  << ",\"bos_id\":" << bos_id
                  << ",\"eos_id\":" << eos_id << "}\n";
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (cases_path.empty() || out_dir.empty()) {
        std::cerr << "[-] --cases and --out-dir are required for mode=" << mode << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::vector<eval_native::EvalCase> cases;
    std::string err;
    if (!eval_native::load_cases_jsonl(cases_path, cases, err)) {
        std::cerr << "[-] Failed to load cases: " << err << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    eval_native::ensure_directory(out_dir);

    // -------------------------------------------------------------------------
    // MODE: tokenize (chat template rendering + token ID extraction)
    // -------------------------------------------------------------------------
    if (mode == "tokenize") {
#ifdef EVAL_HAS_LLAMA_COMMON
        auto tmpls = common_chat_templates_init(model, "");
#endif
        std::ofstream jf(out_dir + "/tokenization.jsonl", std::ios::trunc);
        if (!jf) {
            std::cerr << "[-] Failed to open output tokenization.jsonl\n";
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        for (const auto & c : cases) {
            std::string rendered;
            bool parse_special = true;
            bool use_bos       = add_bos;
            if (!c.messages.empty()) {
#ifdef EVAL_HAS_LLAMA_COMMON
                common_chat_templates_inputs inputs;
                inputs.add_generation_prompt = true;
                inputs.use_jinja             = true;
                inputs.enable_thinking       = enable_thinking;
                for (const auto & m : c.messages) {
                    common_chat_msg cm;
                    cm.role    = m.role;
                    cm.content = m.content;
                    inputs.messages.push_back(std::move(cm));
                }
                auto params = common_chat_templates_apply(tmpls.get(), inputs);
                rendered    = params.prompt.str();
                use_bos     = llama_vocab_get_add_bos(vocab);
#else
                std::vector<llama_chat_message> msgs;
                for (const auto & m : c.messages) msgs.push_back({ m.role.c_str(), m.content.c_str() });
                const char * tmpl = llama_model_chat_template(model, nullptr);
                std::vector<char> buf(65536);
                int32_t n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
                if (n > 0) rendered.assign(buf.data(), static_cast<size_t>(n));
                use_bos = llama_vocab_get_add_bos(vocab);
#endif
            } else {
                rendered      = c.text;
                parse_special = false;
            }

            std::vector<llama_token> toks(rendered.size() + 32);
            int32_t n_tok = llama_tokenize(
                vocab, rendered.c_str(), static_cast<int32_t>(rendered.size()),
                toks.data(), static_cast<int32_t>(toks.size()), use_bos, parse_special);
            if (n_tok < 0) {
                toks.resize(static_cast<size_t>(-n_tok));
                n_tok = llama_tokenize(
                    vocab, rendered.c_str(), static_cast<int32_t>(rendered.size()),
                    toks.data(), static_cast<int32_t>(toks.size()), use_bos, parse_special);
            }
            if (n_tok < 0) n_tok = 0;
            toks.resize(static_cast<size_t>(n_tok));

            jf << "{\"id\":\"" << eval_native::json_escape(c.id)
               << "\",\"vocab_sha256\":\"" << vocab_sha
               << "\",\"rendered_prompt\":\"" << eval_native::json_escape(rendered)
               << "\",\"token_ids\":[";
            for (size_t i = 0; i < toks.size(); ++i) {
                if (i) jf << ",";
                jf << toks[i];
            }
            jf << "]}\n";
        }
        std::cout << "[llama_eval_exporter] Tokenized " << cases.size() << " case(s) -> " << out_dir << "/tokenization.jsonl\n";
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // -------------------------------------------------------------------------
    // Setup llama_context with cb_eval capture hook
    // -------------------------------------------------------------------------
    CaptureState cap;
    cap.d_model = static_cast<size_t>(llama_model_n_embd(model));

    std::vector<std::string> req_tensors = eval_native::split_csv(tensors_csv);
    bool save_logits = false;
    for (const auto & t : req_tensors) {
        if (t == "logits") {
            save_logits = true;
        } else if (t == "embedding") {
            // Post-lookup embedding tensor names across llama.cpp architectures:
            //   standard (llama/qwen2/qwen3/gemma*): "embd"
            //   qwen35 / bailingmoe3 / clef2 / clover-moe: "model.input_embed"
            //   afmoe: "inp_embd_scaled"
            // NOTE: do NOT capture "inp_embd" (unused float-input placeholder during token decode).
            for (const char * ename : { "embd", "model.input_embed", "inp_embd_scaled" }) {
                cap.wanted_graph_names.insert(ename);
                cap.graph_to_export[ename] = "embedding";
            }
        } else if (t == "final_norm") {
            cap.wanted_graph_names.insert("result_norm");
            cap.graph_to_export["result_norm"] = "final_norm";
        } else if (t.rfind("block_", 0) == 0) {
            std::string gname = "l_out-" + t.substr(6);
            cap.wanted_graph_names.insert(gname);
            cap.graph_to_export[gname] = t;
        }
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = static_cast<uint32_t>(ctx_size);
    cparams.n_batch              = static_cast<uint32_t>(batch_size);
    cparams.n_ubatch             = static_cast<uint32_t>(batch_size);
    cparams.n_threads            = n_threads;
    cparams.n_threads_batch      = n_threads;
    cparams.type_k               = parse_kv_type(kv_dtype_str);
    cparams.type_v               = parse_kv_type(kv_dtype_str);
    if (!cap.wanted_graph_names.empty()) {
        cparams.cb_eval           = eval_capture_cb;
        cparams.cb_eval_user_data = &cap;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "[-] Failed to create llama_context\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const std::string gguf_sha = eval_native::sha256_file(model_path);

    // -------------------------------------------------------------------------
    // MODE: forced_tokens
    // -------------------------------------------------------------------------
    if (mode == "forced_tokens") {
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        for (const auto & c : cases) {
            if (c.ids.size() < 2 || c.positions.empty()) {
                std::cerr << "[-] Skipping invalid forced_tokens case: " << c.id << "\n";
                continue;
            }
            if (!c.vocab_sha256.empty() && c.vocab_sha256 != vocab_sha) {
                std::cerr << "[-] vocab_sha256 mismatch on case " << c.id
                          << " (case=" << c.vocab_sha256 << ", model=" << vocab_sha << ")\n";
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }

            llama_memory_clear(llama_get_memory(ctx), true);
            cap.captured.clear();

            const size_t n_pos = c.positions.size();
            std::vector<double> target_logprobs(n_pos, 0.0);
            std::vector<float>  all_logits;
            if (save_logits) all_logits.resize(n_pos * static_cast<size_t>(n_vocab));

            // Map abs position -> index in c.positions
            std::map<int32_t, size_t> pos_to_out_idx;
            for (size_t i = 0; i < n_pos; ++i) pos_to_out_idx[c.positions[i]] = i;

            for (size_t offset = 0; offset < c.ids.size(); offset += static_cast<size_t>(batch_size)) {
                const size_t chunk_len = std::min(static_cast<size_t>(batch_size), c.ids.size() - offset);
                llama_batch_ext_clear(batch);
                cap.chunk_local_pos.clear();
                cap.n_chunk_tokens = chunk_len;

                std::vector<std::pair<int32_t, size_t>> batch_logit_slots; // (batch_idx, out_idx)
                for (size_t j = 0; j < chunk_len; ++j) {
                    const int32_t abs_p = static_cast<int32_t>(offset + j);
                    const int32_t bidx  = llama_batch_ext_add_token(batch, 0, c.ids[offset + j]);
                    const llama_pos lp  = abs_p;
                    llama_batch_ext_set_pos(batch, bidx, &lp);
                    auto pit = pos_to_out_idx.find(abs_p);
                    if (pit != pos_to_out_idx.end()) {
                        llama_batch_ext_set_output_logits(batch, bidx, true);
                        cap.chunk_local_pos.push_back(j);
                        batch_logit_slots.push_back({ bidx, pit->second });
                    }
                }

                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                    std::cerr << "[-] llama_process failed on case " << c.id << " offset=" << offset << "\n";
                    llama_batch_ext_free(batch);
                    llama_free(ctx);
                    llama_model_free(model);
                    llama_backend_free();
                    return 1;
                }

                for (const auto & slot : batch_logit_slots) {
                    const float * row = llama_get_logits_ith(ctx, slot.first);
                    if (!row) {
                        std::cerr << "[-] llama_get_logits_ith returned null for batch_idx=" << slot.first << "\n";
                        llama_batch_ext_free(batch);
                        llama_free(ctx);
                        llama_model_free(model);
                        llama_backend_free();
                        return 1;
                    }
                    const int32_t target_tok = c.ids[static_cast<size_t>(c.positions[slot.second]) + 1];
                    target_logprobs[slot.second] = eval_native::compute_target_logprob_f64(
                        row, static_cast<size_t>(n_vocab), target_tok);
                    if (save_logits) {
                        std::memcpy(all_logits.data() + slot.second * static_cast<size_t>(n_vocab),
                                    row, static_cast<size_t>(n_vocab) * sizeof(float));
                    }
                }
            }

            eval_native::NpzWriter npz;
            npz.add_i32("ids", c.ids.data(), { c.ids.size() });
            npz.add_i32("positions", c.positions.data(), { n_pos });
            npz.add_utf32_scalar("vocab_sha256", vocab_sha);
            npz.add_f64("target_logprobs", target_logprobs.data(), { n_pos });
            for (const auto & kv : cap.captured) {
                if (kv.second.size() == n_pos * cap.d_model) {
                    npz.add_f32(kv.first, kv.second.data(), { n_pos, cap.d_model });
                } else {
                    std::cerr << "[!] Warning: tensor " << kv.first << " captured "
                              << kv.second.size() << " floats (expected " << (n_pos * cap.d_model) << ")\n";
                }
            }
            if (save_logits) {
                npz.add_f32("logits", all_logits.data(), { n_pos, static_cast<size_t>(n_vocab) });
            }

            const std::string suite_dir = suite_override.empty() ? c.suite : suite_override;
            const std::string out_path  = out_dir + "/" + suite_dir + "/" + c.id + ".npz";
            if (!npz.save(out_path)) {
                std::cerr << "[-] Failed to write " << out_path << "\n";
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            std::cout << "[llama_eval_exporter] " << suite_dir << "/" << c.id
                      << " (" << c.ids.size() << " tok, " << n_pos << " pos) -> " << out_path << "\n";
        }
        llama_batch_ext_free(batch);
    } else if (mode == "generate") {
        // Greedy deterministic generation from frozen token IDs
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        std::ofstream jf(out_dir + "/generated.jsonl", std::ios::trunc);
        for (const auto & c : cases) {
            if (c.ids.empty()) continue;
            llama_memory_clear(llama_get_memory(ctx), true);
            for (size_t off = 0; off < c.ids.size(); off += static_cast<size_t>(batch_size)) {
                const size_t len = std::min(static_cast<size_t>(batch_size), c.ids.size() - off);
                llama_batch_ext_clear(batch);
                for (size_t j = 0; j < len; ++j) {
                    int32_t bidx = llama_batch_ext_add_token(batch, 0, c.ids[off + j]);
                    llama_pos lp = static_cast<llama_pos>(off + j);
                    llama_batch_ext_set_pos(batch, bidx, &lp);
                    if (off + j + 1 == c.ids.size()) llama_batch_ext_set_output_logits(batch, bidx, true);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
            }
            std::vector<int32_t> gen_ids;
            std::vector<double>  gen_lps;
            int32_t cur_pos = static_cast<int32_t>(c.ids.size());
            for (int step = 0; step < c.max_tokens && cur_pos < ctx_size; ++step) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                if (!logits) break;
                int32_t best_id = 0;
                for (int32_t i = 1; i < n_vocab; ++i) {
                    if (logits[i] > logits[best_id]) best_id = i;
                }
                if (llama_vocab_is_eog(vocab, best_id)) break;
                gen_ids.push_back(best_id);
                gen_lps.push_back(eval_native::compute_target_logprob_f64(logits, static_cast<size_t>(n_vocab), best_id));
                llama_batch_ext_clear(batch);
                int32_t bidx = llama_batch_ext_add_token(batch, 0, best_id);
                llama_pos lp = cur_pos++;
                llama_batch_ext_set_pos(batch, bidx, &lp);
                llama_batch_ext_set_output_logits(batch, bidx, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
            }
            jf << "{\"id\":\"" << eval_native::json_escape(c.id) << "\",\"generated_ids\":[";
            for (size_t i = 0; i < gen_ids.size(); ++i) { if (i) jf << ","; jf << gen_ids[i]; }
            jf << "],\"vocab_sha256\":\"" << vocab_sha << "\"}\n";
        }
        llama_batch_ext_free(batch);
    }

    // Write trace_manifest.json for automatic provenance verification
    {
        std::ofstream mf(out_dir + "/trace_manifest.json", std::ios::trunc);
        mf << "{\n"
           << "  \"engine\": \"llama_cpp\",\n"
           << "  \"mode\": \"" << eval_native::json_escape(mode) << "\",\n"
           << "  \"model_path\": \"" << eval_native::json_escape(model_path) << "\",\n"
           << "  \"gguf_sha256\": \"" << gguf_sha << "\",\n"
           << "  \"vocab_sha256\": \"" << vocab_sha << "\",\n"
           << "  \"ctx_size\": " << ctx_size << ",\n"
           << "  \"batch_size\": " << batch_size << ",\n"
           << "  \"kv_dtype\": \"" << eval_native::json_escape(kv_dtype_str) << "\",\n"
           << "  \"n_gpu_layers\": " << n_gpu_layers << "\n"
           << "}\n";
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
