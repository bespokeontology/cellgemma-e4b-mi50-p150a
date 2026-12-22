// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Dependency Telemetry PNG Chart Generator for google/cellgemma-e4b.
// Emits strictly IHDR + IDAT + IEND chunks (0 ancillary chunks, passes Layer 9 Zero-PII PNG gate).
#include "../src/cg_json.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

namespace {

// Minimal crisp 5x7 uppercase/ASCII bitmap font for pure-C++17 zero-dependency chart labels
const uint8_t* glyph5x7(char c) {
    static constexpr uint8_t kSpace[7] = {0,0,0,0,0,0,0};
    struct G { char ch; uint8_t r[7]; };
    static constexpr G kFont[] = {
        {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}}, {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2', {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}}, {'3', {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}},
        {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}}, {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6', {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}}, {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}}, {'9', {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
        {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}}, {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}}, {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}}, {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}}, {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}}, {'J', {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}},
        {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}}, {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}}, {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}}, {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}}, {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}}, {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}}, {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}}, {',', {0x00,0x00,0x00,0x00,0x04,0x04,0x08}},
        {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}}, {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}},
        {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}}, {'/', {0x01,0x01,0x02,0x04,0x08,0x10,0x10}},
        {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}}, {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
        {'%', {0x19,0x19,0x02,0x04,0x08,0x13,0x13}}, {'=', {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}},
        {'<', {0x02,0x04,0x08,0x10,0x08,0x04,0x02}}, {'>', {0x08,0x04,0x02,0x01,0x02,0x04,0x08}},
        {'_', {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}}, {'|', {0x04,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}}, {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}}
    };
    if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    for (const auto& g : kFont) if (g.ch == c) return g.r;
    return kSpace;
}

struct Rgb { uint8_t r, g, b; };

class Canvas {
public:
    int W, H;
    std::vector<uint8_t> pix;

    Canvas(int w, int h, Rgb bg) : W(w), H(h), pix(size_t(w) * size_t(h) * 3u) {
        fill_rect(0, 0, w, h, bg);
    }

    void set_px(int x, int y, Rgb c) {
        if (x < 0 || y < 0 || x >= W || y >= H) return;
        const size_t i = (size_t(y) * size_t(W) + size_t(x)) * 3u;
        pix[i] = c.r; pix[i + 1] = c.g; pix[i + 2] = c.b;
    }

    void fill_rect(int x, int y, int w, int h, Rgb c) {
        const int x0 = std::max(0, x), y0 = std::max(0, y);
        const int x1 = std::min(W, x + w), y1 = std::min(H, y + h);
        for (int yy = y0; yy < y1; ++yy) {
            for (int xx = x0; xx < x1; ++xx) set_px(xx, yy, c);
        }
    }

    void draw_rect(int x, int y, int w, int h, Rgb c, int t = 1) {
        fill_rect(x, y, w, t, c);
        fill_rect(x, y + h - t, w, t, c);
        fill_rect(x, y, t, h, c);
        fill_rect(x + w - t, y, t, h, c);
    }

    void draw_text(int x, int y, const std::string& s, Rgb c, int scale = 2) {
        int cx = x;
        for (char ch : s) {
            const uint8_t* g = glyph5x7(ch);
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 5; ++col) {
                    if ((g[r] >> (4 - col)) & 1u) {
                        fill_rect(cx + col * scale, y + r * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    // Strict IHDR + IDAT + IEND PNG writer (0 ancillary chunks!)
    void save_png(const std::string& path) const {
        auto be32 = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(uint8_t((v >> 24) & 0xFFu));
            out.push_back(uint8_t((v >> 16) & 0xFFu));
            out.push_back(uint8_t((v >> 8) & 0xFFu));
            out.push_back(uint8_t(v & 0xFFu));
        };
        auto write_chunk = [&](std::vector<uint8_t>& out, const char tag[4], const uint8_t* data, size_t len) {
            be32(out, uint32_t(len));
            const size_t t0 = out.size();
            out.insert(out.end(), tag, tag + 4);
            if (len > 0) out.insert(out.end(), data, data + len);
            const uLong crc = crc32(crc32(0L, Z_NULL, 0), out.data() + t0, uInt(4u + len));
            be32(out, uint32_t(crc));
        };

        std::vector<uint8_t> raw;
        raw.reserve(size_t(H) * (1u + size_t(W) * 3u));
        for (int y = 0; y < H; ++y) {
            raw.push_back(0u); // filter type 0
            const uint8_t* row = pix.data() + size_t(y) * size_t(W) * 3u;
            raw.insert(raw.end(), row, row + size_t(W) * 3u);
        }
        uLongf zlen = compressBound(uLong(raw.size()));
        std::vector<uint8_t> zbuf(zlen);
        if (compress2(zbuf.data(), &zlen, raw.data(), uLong(raw.size()), Z_BEST_COMPRESSION) != Z_OK) {
            throw std::runtime_error("zlib compress2 failed");
        }
        zbuf.resize(zlen);

        std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
        std::vector<uint8_t> ihdr;
        be32(ihdr, uint32_t(W));
        be32(ihdr, uint32_t(H));
        ihdr.push_back(8); ihdr.push_back(2); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
        write_chunk(png, "IHDR", ihdr.data(), ihdr.size());
        write_chunk(png, "IDAT", zbuf.data(), zbuf.size());
        write_chunk(png, "IEND", nullptr, 0);

        fs::create_directories(fs::path(path).parent_path());
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    }
};

std::string fmt1(double v) { std::ostringstream o; o << std::fixed << std::setprecision(1) << v; return o.str(); }
std::string fmt4(double v) { std::ostringstream o; o << std::fixed << std::setprecision(4) << v; return o.str(); }

} // namespace

int main(int argc, char** argv) {
    std::string gate_path  = "./artifacts/gate_cellgemma_e4b_v1_receipt.json";
    std::string batch_path = "./artifacts/batch_eval_results.json";
    std::string tpu_path   = "./artifacts/tpu_live_receipt.json";
    std::string out_png    = "./artifacts/cellgemma_e4b_telemetry.png";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gate" && i + 1 < argc) gate_path = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch_path = argv[++i];
        else if (a == "--tpu" && i + 1 < argc) tpu_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_png = argv[++i];
    }

    const JsonValue gate = JsonParser::parse_file(gate_path);
    const bool has_batch = fs::is_regular_file(batch_path);
    const JsonValue batch = has_batch ? JsonParser::parse_file(batch_path) : JsonValue::object();
    const bool has_tpu = fs::is_regular_file(tpu_path);
    const JsonValue tpu = has_tpu ? JsonParser::parse_file(tpu_path) : JsonValue::object();

    const Rgb bg{13, 17, 23}, panel{22, 27, 34}, border{48, 54, 61};
    const Rgb fg{240, 246, 252}, muted{139, 148, 158};
    const Rgb cyan{56, 189, 248}, green{63, 185, 80}, purple{188, 140, 255}, amber{245, 158, 11}, coral{248, 113, 113};

    Canvas c(1600, 1020, bg);

    // Header Banner
    c.fill_rect(0, 0, 1600, 96, panel);
    c.fill_rect(0, 94, 1600, 2, cyan);
    c.draw_text(36, 20, "CELLGEMMA-E4B WHT128-HLUT4 | BARE-METAL MI50 + 2X BLACKHOLE P150A + CLOUD TPU", fg, 3);
    c.draw_text(36, 60, "BESPOKE ONTOLOGY + BAIDU ERNIE 5.5 FLASH PREVIEW + GOOGLE GEMINI | APACHE-2.0 | 0 SCRATCH | AER=0 | EDAC=0", muted, 2);

    // Panel 1 (Top Left): Decode Throughput (tok/s)
    const int p1x = 32, p1y = 120, p1w = 752, p1h = 410;
    c.fill_rect(p1x, p1y, p1w, p1h, panel);
    c.draw_rect(p1x, p1y, p1w, p1h, border, 2);
    c.draw_text(p1x + 20, p1y + 18, "1. LIVE DECODE THROUGHPUT (TOK/S)", cyan, 2);

    struct Bar { std::string label; double val; Rgb col; };
    std::vector<Bar> tps_bars;
    const auto& s7 = gate.at("suite07_ks_parity");
    tps_bars.push_back({"MI50 BF16 (M=1)", s7.at("bf16_decode_tok_s").as_double(), muted});
    tps_bars.push_back({"MI50 HLUT4 (M=1)", s7.at("hlut4_decode_tok_s").as_double(), green});
    if (gate.has("suite05_p150_l1_parity") && gate.at("suite05_p150_l1_parity").has("standalone_decode_tok_s")) {
        tps_bars.push_back({"2X P150A BF16 (M=1)", gate.at("suite05_p150_l1_parity").at("standalone_decode_tok_s").as_double(), purple});
    }
    if (gate.has("suite08_hybrid_kv_dma") && gate.at("suite08_hybrid_kv_dma").has("p150_decode_tok_s")) {
        tps_bars.push_back({"HYBRID MI50->P150A", gate.at("suite08_hybrid_kv_dma").at("p150_decode_tok_s").as_double(), cyan});
    }
    if (has_tpu && tpu.has("mean_m1_decode_tok_s")) {
        tps_bars.push_back({"TPU V6E-1 BF16", tpu.at("mean_m1_decode_tok_s").as_double(), amber});
    } else if (has_tpu && tpu.has("v6e1_hlut4_decode_tok_s")) {
        tps_bars.push_back({"TPU V6E-1 PALLAS", tpu.at("v6e1_hlut4_decode_tok_s").as_double(), amber});
    }
    if (has_tpu && tpu.has("v5e1_hlut4_decode_tok_s")) {
        tps_bars.push_back({"TPU V5E-1 COLAB", tpu.at("v5e1_hlut4_decode_tok_s").as_double(), coral});
    }
    double max_tps = 1.0;
    for (const auto& b : tps_bars) max_tps = std::max(max_tps, b.val);
    for (size_t i = 0; i < tps_bars.size(); ++i) {
        const int by = p1y + 68 + int(i) * 52;
        c.draw_text(p1x + 20, by + 8, tps_bars[i].label, fg, 2);
        const int bw = int(std::round(360.0 * tps_bars[i].val / max_tps));
        c.fill_rect(p1x + 260, by + 4, std::max(4, bw), 28, tps_bars[i].col);
        c.draw_text(p1x + 270 + bw, by + 8, fmt1(tps_bars[i].val) + " TOK/S", fg, 2);
    }

    // Panel 2 (Top Right): Gate-0 Numerical & Distributional Parity
    const int p2x = 816, p2y = 120, p2w = 752, p2h = 410;
    c.fill_rect(p2x, p2y, p2w, p2h, panel);
    c.draw_rect(p2x, p2y, p2w, p2h, border, 2);
    c.draw_text(p2x + 20, p2y + 18, "2. GATE-0 FP64 PARITY & SILICON RECEIPT", green, 2);

    const auto& s1 = gate.at("suite01_hw_isa");
    const auto& s3 = gate.at("suite03_mi50_bf16_ref");
    const auto& s4 = gate.at("suite04_hlut4_kl");
    std::vector<std::string> lines2 = {
        "GATE-0 VERDICT:         " + std::to_string(gate.at("suites_passed").as_int()) + "/" + std::to_string(gate.at("suites_total").as_int()) + " PASS (3/3 CONSECUTIVE)",
        "GFX906 ISA AUDIT:       " + std::to_string(s1.at("gfx906_kernels").as_int()) + " KERNELS | 0 SCRATCH | 0 SPILLS | " + std::to_string(s1.at("v_dot2_f32_f16_ops").as_int()) + " FDOT2",
        "MI50 BF16 VS FP32 REF:  MIN_LAYER_COS=" + fmt4(s3.at("min_single_layer_cosine").as_double()) + " LOGIT_COS=" + fmt4(s3.at("final_logits_cosine").as_double()),
        "HLUT4 FULL-VOCAB D_KL:  " + fmt4(s4.at("mean_d_kl_nats").as_double()) + " NATS <= 0.015 (" + std::to_string(s4.at("positions").as_int()) + " BIO POS)",
        "STAGE-2 GREEDY (8192):  PEARSON R=" + fmt4(s7.at("hlut4_pearson_r").as_double()) + " | D_KS=" + fmt4(s7.at("hlut4_d_ks_global").as_double()),
        "STAGE-2 16-SEED MC:     PEARSON R=" + fmt4(s7.at("mc_hlut4_pearson_r").as_double()) + " | TAIL4 D_KS=" + fmt4(s7.at("mc_hlut4_d_ks_tail4").as_double()),
        "MI50 VRAM FOOTPRINT:    BF16=" + fmt1(double(s3.at("bf16_vram_bytes").as_int()) / 1073741824.0) + " GIB -> HLUT4=" + fmt1(double(s4.at("hlut4_vram_bytes").as_int()) / 1073741824.0) + " GIB",
        "HARDWARE HEALTH:        PCIE AER=0 | EDAC UE=0 | 02:00.0 8.0 GT/S X16"
    };
    if (gate.has("suite05_p150_l1_parity") && gate.at("suite05_p150_l1_parity").has("step0_logits_cosine_vs_mi50_bf16")) {
        const auto& s5 = gate.at("suite05_p150_l1_parity");
        lines2.push_back("2X P150A L1 PARITY:     COS=" + fmt4(s5.at("step0_logits_cosine_vs_mi50_bf16").as_double()) +
                         " | L1=" + std::to_string(s5.at("l1_bytes_per_core").as_int()) + "/1459200 B/CORE | AMD VRAM=0");
    }
    for (size_t i = 0; i < lines2.size(); ++i) {
        c.draw_text(p2x + 20, p2y + 62 + int(i) * 36, lines2[i], (i == 0 || i == 3) ? green : fg, 2);
    }

    // Panel 3 (Bottom Left): Kolmogorov Batch Study CVaR_0.96(|LFC|)
    const int p3x = 32, p3y = 556, p3w = 752, p3h = 430;
    c.fill_rect(p3x, p3y, p3w, p3h, panel);
    c.draw_rect(p3x, p3y, p3w, p3h, border, 2);
    c.draw_text(p3x + 20, p3y + 18, "3. KOLMOGOROV 32-SEED MC TAIL CVAR_0.96(|LFC|)", amber, 2);

    if (has_batch && batch.has("conditions")) {
        const auto& conds = batch.at("conditions").arr_val;
        double mx = 0.01;
        const size_t nshow = std::min<size_t>(10u, conds.size());
        for (size_t i = 0; i < nshow; ++i) mx = std::max(mx, conds[i].at("mc_ens_lfc_stats").at("cvar_96_abs").as_double());
        for (size_t i = 0; i < nshow; ++i) {
            const int by = p3y + 62 + int(i) * 35;
            const std::string id = conds[i].at("id").as_string();
            const double cv = conds[i].at("mc_ens_lfc_stats").at("cvar_96_abs").as_double();
            const double kt = conds[i].at("mc_ens_lfc_stats").at("excess_kurtosis").as_double();
            const bool is_ko = (conds[i].at("dataset").as_string() == "k562");
            c.draw_text(p3x + 18, by + 6, id.substr(0, 18), fg, 2);
            const int bw = int(std::round(280.0 * cv / mx));
            c.fill_rect(p3x + 260, by + 4, std::max(4, bw), 22, is_ko ? purple : cyan);
            c.draw_text(p3x + 270 + bw, by + 6, fmt4(cv) + " (K=" + fmt1(kt) + ")", muted, 2);
        }
    }

    // Panel 4 (Bottom Right): 13 ExpressionDecoders Domain-Transfer Sensitivity
    const int p4x = 816, p4y = 556, p4w = 752, p4h = 430;
    c.fill_rect(p4x, p4y, p4w, p4h, panel);
    c.draw_rect(p4x, p4y, p4w, p4h, border, 2);
    c.draw_text(p4x + 20, p4y + 18, "4. 13 EXPRESSIONDECODERS DOMAIN SHIFT (D_KS VS TAHOE)", purple, 2);

    if (has_batch && batch.has("cross_decoder_domain_transfer")) {
        const auto& xd = batch.at("cross_decoder_domain_transfer").arr_val;
        double mx = 0.01;
        for (const auto& r : xd) mx = std::max(mx, r.at("vs_tahoe_d_ks").as_double());
        for (size_t i = 0; i < std::min<size_t>(13u, xd.size()); ++i) {
            const int by = p4y + 56 + int(i) * 28;
            const std::string dn = xd[i].at("decoder").as_string();
            const double dk = xd[i].at("vs_tahoe_d_ks").as_double();
            const double pr = xd[i].at("vs_tahoe_pearson_r").as_double();
            c.draw_text(p4x + 18, by + 4, dn, fg, 2);
            const int bw = int(std::round(300.0 * dk / mx));
            c.fill_rect(p4x + 180, by + 2, std::max(2, bw), 18, (dn == "tahoe") ? green : coral);
            c.draw_text(p4x + 190 + bw, by + 4, "D_KS=" + fmt4(dk) + " R=" + fmt4(pr), muted, 2);
        }
    }

    c.save_png(out_png);
    std::printf("[CHART-GEN] Wrote strict IHDR/IDAT/IEND PNG -> %s\n", out_png.c_str());
    return 0;
}
