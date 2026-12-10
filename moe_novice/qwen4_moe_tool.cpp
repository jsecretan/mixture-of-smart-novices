// Standalone zero-training MoE router-profiling & wrong-expert-routing harness for llama.cpp GGUF MoEs
// (specifically verified on Qwen4-35B-A3B-UD-Q4_K_XL: 40 layers x 256 experts, top-8).
//
// Zero changes to llama.cpp! Uses llama_context_params::cb_eval to:
//   1. Observe `ffn_moe_probs-<il>` during profiling passes (`cmd: "profile"`)
//   2. Modify `ffn_moe_logits-<il>` in-place right BEFORE ggml_soft_max & ggml_argsort_top_k (`cmd: "set_bias"`)
//
// Protocol: JSON lines on stdin -> JSON lines on stdout.
#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

struct MoeHookState {
    int n_layer = 0;
    int n_expert = 0;
    bool profiling = false;
    bool bias_active = false;
    float shared_scale = 1.0f;
    int shared_min_layer = 4;
    std::vector<std::vector<double>> prof_sum;
    std::vector<int64_t> prof_cnt;
    std::vector<std::vector<float>> bias;
    std::vector<float> scratch;
    int64_t hook_hits_logits = 0;
    int64_t hook_hits_probs = 0;
    int64_t hook_hits_shared = 0;
};

static int parse_layer_suffix(const char * name, const char * prefix) {
    size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return -1;
    char * endp = nullptr;
    long v = std::strtol(name + plen, &endp, 10);
    if (endp == name + plen || *endp != '\0') return -1;
    return (int) v;
}

static bool moe_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<MoeHookState *>(user_data);
    if (!t || !t->name[0]) return false;

    const int il_logits = parse_layer_suffix(t->name, "ffn_moe_logits-");
    const int il_probs  = parse_layer_suffix(t->name, "ffn_moe_probs-");
    const int il_shared = parse_layer_suffix(t->name, "shared_expert_gate_sigmoid-");

    if (ask) {
        if (st->bias_active && il_logits >= 0 && il_logits < st->n_layer) return true;
        if (st->profiling   && il_probs  >= 0 && il_probs  < st->n_layer) return true;
        if (st->bias_active && st->shared_scale != 1.0f && il_shared >= st->shared_min_layer && il_shared < st->n_layer) return true;
        return false;
    }

    if (t->type != GGML_TYPE_F32) return true;

    if (st->bias_active && st->shared_scale != 1.0f && il_shared >= st->shared_min_layer && il_shared < st->n_layer) {
        const int64_t n_el = ggml_nelements(t);
        if (n_el > 0) {
            st->scratch.resize((size_t) n_el);
            ggml_backend_tensor_get(t, st->scratch.data(), 0, (size_t) n_el * sizeof(float));
            for (int64_t i = 0; i < n_el; ++i) st->scratch[i] *= st->shared_scale;
            ggml_backend_tensor_set(t, st->scratch.data(), 0, (size_t) n_el * sizeof(float));
            st->hook_hits_shared++;
        }
        return true;
    }

    const int64_t n_exp = t->ne[0];
    const int64_t n_tok = t->ne[1];
    const int64_t n_el  = n_exp * n_tok;
    if (n_el <= 0 || n_exp != st->n_expert) return true;

    st->scratch.resize((size_t) n_el);
    ggml_backend_tensor_get(t, st->scratch.data(), 0, (size_t) n_el * sizeof(float));

    if (st->profiling && il_probs >= 0 && il_probs < st->n_layer) {
        auto & acc = st->prof_sum[il_probs];
        for (int64_t ti = 0; ti < n_tok; ++ti) {
            const float * row = st->scratch.data() + ti * n_exp;
            for (int64_t e = 0; e < n_exp; ++e) {
                acc[e] += (double) row[e];
            }
        }
        st->prof_cnt[il_probs] += n_tok;
        st->hook_hits_probs++;
    }

    if (st->bias_active && il_logits >= 0 && il_logits < st->n_layer) {
        const auto & b = st->bias[il_logits];
        bool any = false;
        for (float v : b) { if (v != 0.0f) { any = true; break; } }
        if (any) {
            for (int64_t ti = 0; ti < n_tok; ++ti) {
                float * row = st->scratch.data() + ti * n_exp;
                for (int64_t e = 0; e < n_exp; ++e) {
                    if (b[e] != 0.0f) row[e] += b[e];
                }
            }
            ggml_backend_tensor_set(t, st->scratch.data(), 0, (size_t) n_el * sizeof(float));
            st->hook_hits_logits++;
        }
    }

    return true;
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & s, bool add_bos) {
    int n = -llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), nullptr, 0, add_bos, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks((size_t) n);
    int m = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), toks.data(), n, add_bos, true);
    if (m < 0) return {};
    toks.resize((size_t) m);
    return toks;
}

static std::string token_to_str(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string out((size_t)(-n), '\0');
        llama_token_to_piece(vocab, tok, out.data(), -n, 0, true);
        return out;
    }
    return std::string(buf, (size_t) n);
}

static bool decode_prompt(llama_context * ctx, const std::vector<llama_token> & toks, int n_batch) {
    llama_memory_clear(llama_get_memory(ctx), true);
    for (size_t i = 0; i < toks.size(); i += (size_t) n_batch) {
        int chunk = (int) std::min<size_t>((size_t) n_batch, toks.size() - i);
        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(toks.data() + i), chunk);
        if (llama_decode(ctx, batch) != 0) return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path = "/mnt/ml/models/gguf/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    int n_ctx = 4096;
    int n_batch = 512;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }

    // Silence noisy llama.cpp info logs on stderr except errors
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    float split[2] = {52.0f, 48.0f};
    mparams.tensor_split = split;
    llama_model_tensor_buft_override overrides[2] = {
        {"per_layer_token_embd", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    mparams.tensor_buft_overrides = overrides;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_layer = llama_model_n_layer(model);

    // Read n_expert from GGUF metadata
    int n_expert = 256;
    char mbuf[64] = {0};
    if (llama_model_meta_val_str(model, "qwen4exp.expert_count", mbuf, sizeof(mbuf)) > 0 ||
        llama_model_meta_val_str(model, "qwen35moe.expert_count", mbuf, sizeof(mbuf)) > 0 ||
        llama_model_meta_val_str(model, "qwen3moe.expert_count", mbuf, sizeof(mbuf)) > 0) {
        n_expert = std::atoi(mbuf);
    }

    MoeHookState st;
    st.n_layer = n_layer;
    st.n_expert = n_expert;
    st.prof_sum.assign(n_layer, std::vector<double>(n_expert, 0.0));
    st.prof_cnt.assign(n_layer, 0);
    st.bias.assign(n_layer, std::vector<float>(n_expert, 0.0f));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 16;
    cparams.cb_eval = moe_eval_cb;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to init context\n");
        return 1;
    }

    const char * tmpl = llama_model_chat_template(model, nullptr);
    json ready = {
        {"status", "ready"},
        {"n_layer", n_layer},
        {"n_expert", n_expert},
        {"has_template", tmpl != nullptr},
    };
    std::cout << ready.dump() << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json req;
        try {
            req = json::parse(line);
        } catch (...) {
            std::cout << json({{"error", "bad_json"}}).dump() << std::endl;
            continue;
        }
        std::string cmd = req.value("cmd", "");

        if (cmd == "quit") break;

        if (cmd == "clear_bias") {
            st.bias_active = false;
            st.shared_scale = 1.0f;
            for (auto & r : st.bias) std::fill(r.begin(), r.end(), 0.0f);
            std::cout << json({{"ok", true}}).dump() << std::endl;
            continue;
        }

        if (cmd == "set_bias") {
            for (auto & r : st.bias) std::fill(r.begin(), r.end(), 0.0f);
            if (req.contains("bias")) {
                const auto & b = req["bias"];
                for (int li = 0; li < std::min<int>(n_layer, (int) b.size()); ++li) {
                    for (int e = 0; e < std::min<int>(n_expert, (int) b[li].size()); ++e) {
                        st.bias[li][e] = b[li][e].get<float>();
                    }
                }
            }
            st.shared_scale = req.value("shared_scale", 1.0f);
            st.shared_min_layer = req.value("shared_min_layer", 4);
            st.bias_active = true;
            st.hook_hits_logits = 0;
            st.hook_hits_shared = 0;
            std::cout << json({{"ok", true}}).dump() << std::endl;
            continue;
        }

        if (cmd == "profile") {
            for (auto & r : st.prof_sum) std::fill(r.begin(), r.end(), 0.0);
            std::fill(st.prof_cnt.begin(), st.prof_cnt.end(), 0);
            st.hook_hits_probs = 0;
            bool prev_bias = st.bias_active;
            st.bias_active = false;
            st.profiling = true;
            for (const auto & item : req["texts"]) {
                auto toks = tokenize_str(vocab, item.get<std::string>(), true);
                if (!toks.empty()) decode_prompt(ctx, toks, n_batch);
            }
            st.profiling = false;
            st.bias_active = prev_bias;
            json probs = json::array();
            for (int li = 0; li < n_layer; ++li) {
                json row = json::array();
                double denom = (double) std::max<int64_t>(1, st.prof_cnt[li]);
                for (int e = 0; e < n_expert; ++e) row.push_back(st.prof_sum[li][e] / denom);
                probs.push_back(std::move(row));
            }
            std::cout << json({{"probs", probs}, {"hits", st.hook_hits_probs}, {"tokens_l0", st.prof_cnt[0]}}).dump() << std::endl;
            continue;
        }

        if (cmd == "mcq") {
            auto toks = tokenize_str(vocab, req["prompt"].get<std::string>(), true);
            if (!decode_prompt(ctx, toks, n_batch)) {
                std::cout << json({{"error", "decode_failed"}}).dump() << std::endl;
                continue;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            const int n_vocab = llama_vocab_n_tokens(vocab);
            // Compute log-sum-exp for normalized log-probs
            float mx = logits[0];
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > mx) mx = logits[i];
            double sum_exp = 0.0;
            for (int i = 0; i < n_vocab; ++i) sum_exp += std::exp((double)(logits[i] - mx));
            double lse = (double) mx + std::log(sum_exp);

            json scores = json::array();
            for (const auto & c : req["choices"]) {
                auto ctoks = tokenize_str(vocab, c.get<std::string>(), false);
                double lp = -1e9;
                if (!ctoks.empty()) lp = (double) logits[ctoks[0]] - lse;
                scores.push_back(lp);
            }
            std::cout << json({{"logprobs", scores}, {"bias_hits", st.hook_hits_logits}}).dump() << std::endl;
            continue;
        }

        if (cmd == "generate") {
            std::string prompt = req["prompt"].get<std::string>();
            int max_toks = req.value("max_tokens", 200);
            float temp = req.value("temp", 0.8f);
            float top_p = req.value("top_p", 0.95f);
            uint32_t seed = req.value("seed", 42u);

            auto toks = tokenize_str(vocab, prompt, true);
            if (!decode_prompt(ctx, toks, n_batch)) {
                std::cout << json({{"error", "decode_failed"}}).dump() << std::endl;
                continue;
            }
            auto sparams = llama_sampler_chain_default_params();
            llama_sampler * smpl = llama_sampler_chain_init(sparams);
            if (temp <= 0.0f) {
                llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
            } else {
                llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
                llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
                llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
                llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
            }

            std::vector<std::string> stops;
            if (req.contains("stop") && req["stop"].is_array()) {
                for (const auto & s : req["stop"]) stops.push_back(s.get<std::string>());
            }

            std::string out_text;
            int generated = 0;
            for (int step = 0; step < max_toks; ++step) {
                llama_token tok = llama_sampler_sample(smpl, ctx, -1);
                if (llama_vocab_is_eog(vocab, tok)) break;
                out_text += token_to_str(vocab, tok);
                generated++;
                bool stopped = false;
                for (const auto & stp : stops) {
                    if (!stp.empty()) {
                        size_t pos = out_text.find(stp);
                        if (pos != std::string::npos) {
                            out_text.resize(pos);
                            stopped = true;
                            break;
                        }
                    }
                }
                if (stopped) break;
                llama_batch b = llama_batch_get_one(&tok, 1);
                if (llama_decode(ctx, b) != 0) break;
            }
            llama_sampler_free(smpl);
            std::cout << json({{"text", out_text}, {"n_tokens", generated}, {"bias_hits", st.hook_hits_logits}, {"shared_hits", st.hook_hits_shared}}).dump() << std::endl;
            continue;
        }

        std::cout << json({{"error", "unknown_cmd"}}).dump() << std::endl;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
