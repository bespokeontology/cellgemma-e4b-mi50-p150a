// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 HTTP/1.1 Perturbation Inference Server for google/cellgemma-e4b (:8056)
// Endpoints:
//   GET  /healthz    -> HTTP 200 JSON (mode, device, VRAM/L1, 13 decoders, AER/EDAC health, parity receipt)
//   POST /v1/infer   -> Stage-1 tokens, Stage-2 continuous vectors, FP64 Kolmogorov distributional metrics & tok/s
//   POST /v1/perturb -> Alias for POST /v1/infer
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_json.hpp"
#include "../src/cg_p150_client.hpp"
#include "../src/cg_stats.hpp"
#include "../src/cg_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

namespace {

volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

int read_hw_err_total() {
    int tot = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
        for (const char* fn : {"aer_dev_fatal", "aer_dev_nonfatal"}) {
            std::ifstream f(entry.path() / fn);
            std::string k;
            long long v = 0;
            while (f >> k >> v) tot += int(v);
        }
    }
    for (const auto& entry : fs::directory_iterator("/sys/devices/system/edac/mc", ec)) {
        std::ifstream f(entry.path() / "ue_count");
        long long v = 0;
        if (f >> v) tot += int(v);
    }
    return tot;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

bool g_ca_statutory_headers = false;

void send_http_json(int fd, int code, const char* status_text, const std::string& body) {
    char hdr[1024];
    // Opt-in regulated deployment flag (--ca-statutory-headers / BESPOKE_CA_STATUTORY_HEADERS=1):
    // California AB 3030 (HSC 1339.75), AB 489, SB 1120 (HSC 1367.01) & Bus. & Prof. 17940 / SB 243 signaling
    const char* ca_hdrs = g_ca_statutory_headers
        ? "X-CA-NonHuman-Automated-System: true\r\n"
          "X-CA-AB489-Licensed-Practitioner: false\r\n"
          "X-CA-AB3030-Human-Review-Required: true\r\n"
          "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n"
        : "";
    const int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        code, status_text, body.size(), ca_hdrs);
    if (n > 0) send_all(fd, hdr, size_t(n));
    send_all(fd, body.data(), body.size());
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (raw.size() < 4u * 1024u * 1024u) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, size_t(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                std::string low = hdrs;
                for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
                const size_t cl_pos = low.find("content-length:");
                if (cl_pos != std::string::npos) {
                    content_len = size_t(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4u + content_len) break;
    }
    if (hdr_end == std::string::npos) return false;
    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    const std::string req_line = raw.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    body   = raw.substr(hdr_end + 4u, std::min(content_len, raw.size() - (hdr_end + 4u)));
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string host         = "127.0.0.1";
    int port                 = 8056;
    std::string mode         = "mi50-hlut4";
    std::string upstream_dir = "./upstream";
    std::string hlut4_path   = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    std::string receipt_path = "./artifacts/gate_cellgemma_e4b_v1_receipt.json";
    std::string shm_name     = "/cellgemma_p150_ipc";
    int device_id            = 0;
    if (const char* env_ca = std::getenv("BESPOKE_CA_STATUTORY_HEADERS");
        env_ca != nullptr && std::strcmp(env_ca, "1") == 0) {
        g_ca_statutory_headers = true;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--ca-statutory-headers") g_ca_statutory_headers = true;
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--upstream" && i + 1 < argc) upstream_dir = argv[++i];
        else if (a == "--hlut4" && i + 1 < argc) hlut4_path = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--shm" && i + 1 < argc) shm_name = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    const auto start_tp = std::chrono::steady_clock::now();
    CellGemmaTokenizer tok;
    tok.load(upstream_dir + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream_dir + "/controls_sample.json");
    const JsonValue kg = JsonParser::parse_file(upstream_dir + "/kg_sentences.json");

    // Preload all 13 Stage-2 ExpressionDecoders into host memory (< 10 MB total!)
    std::unordered_map<std::string, ExpressionDecoder> decoders;
    for (const auto& e : fs::directory_iterator(upstream_dir + "/decoders")) {
        if (!e.is_directory()) continue;
        const std::string name = e.path().filename().string();
        ExpressionDecoder d;
        d.load(upstream_dir, name);
        decoders.emplace(name, std::move(d));
    }

    // Load verified Gate-0 parity fields if receipt is present on disk
    double parity_dkl = 0.0, parity_dks_global = 0.0, parity_dks_tail = 0.0, parity_pearson_r = 0.0;
    if (fs::is_regular_file(receipt_path)) {
        try {
            const JsonValue rec = JsonParser::parse_file(receipt_path);
            if (rec.has("suite04_hlut4_kl")) parity_dkl = rec.at("suite04_hlut4_kl").at("mean_d_kl_nats").as_double();
            if (rec.has("suite07_ks_parity")) {
                const auto& s7 = rec.at("suite07_ks_parity");
                if (s7.has("hlut4_d_ks_global")) parity_dks_global = s7.at("hlut4_d_ks_global").as_double();
                if (s7.has("hlut4_d_ks_tail4"))  parity_dks_tail   = s7.at("hlut4_d_ks_tail4").as_double();
                if (s7.has("hlut4_pearson_r"))   parity_pearson_r  = s7.at("hlut4_pearson_r").as_double();
            }
        } catch (...) {}
    }

    std::unique_ptr<mi50::Mi50Runtime> mi50_rt;
    std::unique_ptr<P150Client> p150_cli;
    // Reject an unrecognised --mode up front: otherwise neither backend is built
    // and the request path below dereferences a null mi50_rt (remote SIGSEGV).
    if (mode != "mi50-bf16" && mode != "mi50-hlut4" && mode != "p150" && mode != "hybrid") {
        std::fprintf(stderr, "[cellgemma-fe] FATAL: unknown --mode '%s'\n", mode.c_str());
        return 1;
    }
    if (mode == "mi50-bf16" || mode == "mi50-hlut4" || mode == "hybrid") {
        mi50::Mi50RuntimeConfig rcfg;
        rcfg.upstream_dir = upstream_dir;
        rcfg.hlut4_path   = hlut4_path;
        rcfg.mode         = (mode == "mi50-hlut4") ? mi50::RuntimeMode::Hlut4 : mi50::RuntimeMode::Bf16;
        rcfg.device_id    = device_id;
        rcfg.max_context  = 16384;
        rcfg.max_prefill_chunk = 6144;
        rcfg.allow_co_resident = true;
        mi50_rt = std::make_unique<mi50::Mi50Runtime>(rcfg);
    }
    if (mode == "p150" || mode == "hybrid") {
        p150_cli = std::make_unique<P150Client>();
        p150_cli->connect(shm_name);
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind"); ::close(srv); return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::perror("listen"); ::close(srv); return 1;
    }
    timeval tv{1, 0};
    ::setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::printf("[CELLGEMMA-FE] Listening on http://%s:%d (mode=%s, decoders=%zu, vram=%.3f GiB)\n",
                host.c_str(), port, mode.c_str(), decoders.size(),
                mi50_rt ? double(mi50_rt->vram_allocated_bytes()) / 1073741824.0 : 0.0);
    std::fflush(stdout);

    std::mutex infer_mu;
    uint64_t req_count = 0;

    while (!g_stop) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cfd < 0) continue;

        timeval ctv{300, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &ctv, sizeof(ctv));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            ::close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/healthz" || path == "/health" || path == "/")) {
            JsonValue h = JsonValue::object();
            h["status"] = "ok";
            h["model"] = "google/cellgemma-e4b";
            h["mode"] = mode;
            h["port"] = port;
            h["decoders_loaded"] = int64_t(decoders.size());
            h["vram_bytes"] = int64_t(mi50_rt ? mi50_rt->vram_allocated_bytes() : 0u);
            h["p150_connected"] = bool(p150_cli && p150_cli->connected());
            if (p150_cli && p150_cli->connected()) {
                h["p150_l1_bytes_per_core"] = int64_t(p150_cli->arena().l1_bytes_per_core);
                h["p150_l1_limit_per_core"] = int64_t(p150_cli->arena().l1_limit_per_core);
            }
            h["hw_err_total"] = read_hw_err_total();
            h["requests_served"] = int64_t(req_count);
            h["uptime_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
            send_http_json(cfd, 200, "OK", h.dumps_compact());
            ::close(cfd);
            continue;
        }

        if (method == "POST" && (path == "/v1/infer" || path == "/v1/perturb")) {
            JsonValue req;
            if (!JsonParser::try_parse(body, req) || !req.is_object()) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid JSON body\"}");
                ::close(cfd);
                continue;
            }
            try {
                const std::string ds = req.has("dataset") ? req.at("dataset").as_string() : "tahoe";
                const int cidx = req.has("cell_idx") ? int(req.at("cell_idx").as_int()) : 0;
                const int top_k_ret = req.has("top_k_genes") ? int(req.at("top_k_genes").as_int()) : 25;

                auto dit = decoders.find(ds);
                if (dit == decoders.end()) throw std::runtime_error("unknown dataset decoder: " + ds);
                const std::string ctrl_ds = controls.has(ds) ? ds : "tahoe";
                const auto cell = load_control_cell(controls, ctrl_ds, cidx, dit->second);

                std::string pert_text;
                if (req.has("perturbation_text") && req.at("perturbation_text").is_string()) {
                    pert_text = req.at("perturbation_text").as_string();
                } else if (req.has("target_gene") && req.at("target_gene").is_string()) {
                    const std::string g = to_upper_ascii(req.at("target_gene").as_string());
                    pert_text = format_gene_knockdown_perturbation(kg.at(g).as_string());
                } else {
                    const std::string dn = req.has("drug_name") ? req.at("drug_name").as_string() : "Panobinostat";
                    const std::string sm = req.has("smiles") ? req.at("smiles").as_string()
                                                             : "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1";
                    const std::string co = req.has("concentration_um")
                                               ? (req.at("concentration_um").is_string()
                                                      ? req.at("concentration_um").as_string()
                                                      : std::to_string(req.at("concentration_um").as_double()))
                                               : "0.5";
                    pert_text = format_small_molecule_perturbation(dn, sm, co);
                }

                SamplingParams sp;
                sp.temperature    = req.has("temperature") ? float(req.at("temperature").as_double()) : 0.0f;
                sp.max_new_tokens = req.has("max_new_tokens") ? int(req.at("max_new_tokens").as_int()) : 512;
                sp.seed           = req.has("seed") ? uint64_t(req.at("seed").as_int()) : 42ULL;
                sp.top_k          = req.has("top_k") ? int(req.at("top_k").as_int()) : 64;
                sp.top_p          = req.has("top_p") ? float(req.at("top_p").as_double()) : 0.95f;

                const std::string wire = wrap_gemma4_turn(
                    build_stage1_prompt_body(pert_text, cell.genes, cell.ctrl_expr, cell.baseline));
                const auto prompt_ids = tok.encode(wire);

                mi50::Mi50Runtime::GenerateResult gen;
                {
                    std::lock_guard<std::mutex> lk(infer_mu);
                    ++req_count;
                    if (mode == "p150") {
                        gen = p150_cli->generate_standalone(prompt_ids, sp);
                    } else if (mode == "hybrid") {
                        auto snap = mi50_rt->export_kv_for_hybrid(prompt_ids);
                        gen = p150_cli->generate_hybrid_from_kv(snap, sp);
                    } else {
                        gen = mi50_rt->generate(prompt_ids, sp);
                    }
                }

                const std::string gen_text = tok.decode(gen.generated_ids, true);
                const auto rec = dit->second.reconstruct(gen_text, cell);
                const auto dist_lfc = summarize_distribution_fp64(rec.predicted_lfc, &rec.residual_vec);
                const auto dist_res = summarize_distribution_fp64(rec.residual_vec, &rec.residual_vec);
                const auto vs_base  = compare_distributions_fp64(cell.baseline, rec.predicted_expr);

                std::vector<int> order(cell.genes.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return rec.predicted_lfc[size_t(a)] > rec.predicted_lfc[size_t(b)];
                });

                JsonValue resp = JsonValue::object();
                resp["mode"] = mode;
                resp["dataset"] = ds;
                resp["cell_idx"] = cidx;
                resp["prompt_tokens"] = gen.prompt_tokens;
                resp["generated_tokens"] = int64_t(gen.generated_ids.size());
                resp["prefill_ms"] = gen.prefill_ms;
                resp["decode_ms"] = gen.decode_ms;
                resp["prefill_tok_s"] = gen.prefill_tok_s;
                resp["decode_tok_s"] = gen.decode_tok_s;
                resp["num_up_genes"] = int64_t(rec.up_genes.size());
                resp["num_down_genes"] = int64_t(rec.down_genes.size());
                resp["stage1_output"] = gen_text;

                JsonValue kstats = JsonValue::object();
                kstats["n_genes"] = dist_lfc.n;
                kstats["nnz_residual"] = dist_res.nnz_residual;
                kstats["lfc_mean"] = dist_lfc.mean;
                kstats["lfc_stddev"] = dist_lfc.stddev;
                kstats["lfc_skewness"] = dist_lfc.skewness;
                kstats["lfc_excess_kurtosis"] = dist_lfc.excess_kurtosis;
                kstats["lfc_var_96_abs"] = dist_lfc.var_96_abs;
                kstats["lfc_cvar_96_abs"] = dist_lfc.cvar_96_abs;
                kstats["lfc_cvar_96_pos"] = dist_lfc.cvar_96_pos;
                kstats["lfc_cvar_96_neg"] = dist_lfc.cvar_96_neg;
                kstats["residual_cvar_96_abs"] = dist_res.cvar_96_abs;
                kstats["residual_l1_norm"] = dist_res.l1_norm;
                kstats["d_ks_expr_vs_baseline"] = vs_base.d_ks_global;
                kstats["w1_expr_vs_baseline"] = vs_base.w1_global;
                kstats["sym_d_kl_expr_vs_baseline"] = vs_base.sym_d_kl;
                resp["kolmogorov_metrics"] = std::move(kstats);

                if (req.has("return_full_vector") && req.at("return_full_vector").as_bool(false)) {
                    JsonValue lfc_arr = JsonValue::array(), res_arr = JsonValue::array();
                    lfc_arr.arr_val.reserve(rec.predicted_lfc.size());
                    res_arr.arr_val.reserve(rec.residual_vec.size());
                    for (float v : rec.predicted_lfc) lfc_arr.arr_val.push_back(double(v));
                    for (float v : rec.residual_vec)  res_arr.arr_val.push_back(double(v));
                    resp["predicted_lfc_vector"] = std::move(lfc_arr);
                    resp["residual_vector"] = std::move(res_arr);
                }

                JsonValue up_arr = JsonValue::array(), dn_arr = JsonValue::array();
                for (const auto& g : rec.up_genes) up_arr.arr_val.push_back(g);
                for (const auto& g : rec.down_genes) dn_arr.arr_val.push_back(g);
                resp["up_genes_ranked"] = std::move(up_arr);
                resp["down_genes_ranked"] = std::move(dn_arr);

                JsonValue top_up = JsonValue::array(), top_dn = JsonValue::array();
                const int nk = std::min(top_k_ret, int(order.size()));
                for (int k = 0; k < nk; ++k) {
                    const int gu = order[size_t(k)];
                    JsonValue ru = JsonValue::object();
                    ru["gene"] = cell.genes[size_t(gu)];
                    ru["lfc"] = double(rec.predicted_lfc[size_t(gu)]);
                    ru["residual"] = double(rec.residual_vec[size_t(gu)]);
                    ru["predicted_expr"] = double(rec.predicted_expr[size_t(gu)]);
                    top_up.arr_val.push_back(std::move(ru));

                    const int gd = order[order.size() - 1u - size_t(k)];
                    JsonValue rd = JsonValue::object();
                    rd["gene"] = cell.genes[size_t(gd)];
                    rd["lfc"] = double(rec.predicted_lfc[size_t(gd)]);
                    rd["residual"] = double(rec.residual_vec[size_t(gd)]);
                    rd["predicted_expr"] = double(rec.predicted_expr[size_t(gd)]);
                    top_dn.arr_val.push_back(std::move(rd));
                }
                resp["top_up_lfc"] = std::move(top_up);
                resp["top_down_lfc"] = std::move(top_dn);

                JsonValue par = JsonValue::object();
                par["d_kl_nats"] = parity_dkl;
                par["d_ks_global"] = parity_dks_global;
                par["d_ks_tail4"] = parity_dks_tail;
                par["pearson_r"] = parity_pearson_r;
                resp["parity_receipt"] = std::move(par);

                send_http_json(cfd, 200, "OK", resp.dumps_compact());
            } catch (const std::exception& ex) {
                JsonValue err = JsonValue::object();
                err["error"] = ex.what();
                send_http_json(cfd, 500, "Internal Server Error", err.dumps_compact());
            }
            ::close(cfd);
            continue;
        }

        send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
        ::close(cfd);
    }

    ::close(srv);
    std::printf("[CELLGEMMA-FE] Graceful shutdown complete.\n");
    return 0;
}
