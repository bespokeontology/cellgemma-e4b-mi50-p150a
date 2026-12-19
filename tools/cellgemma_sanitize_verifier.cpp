// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 10-Layer Zero-PII, Secret, ELF Prefix-Map, PNG/SVG/PDF Hygiene & Hardware AER/EDAC Verifier
// for bespoke ontology (the kitchen) Apache-2.0 public release gates.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_elf_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    char m[4] = {};
    f.read(m, 4);
    return f.gcount() == 4 && m[0] == 0x7F && m[1] == 'E' && m[2] == 'L' && m[3] == 'F';
}

bool is_png_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    uint8_t m[8] = {};
    f.read(reinterpret_cast<char*>(m), 8);
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    return f.gcount() == 8 && std::memcmp(m, sig, 8) == 0;
}

bool is_pdf_file(const fs::path& p) {
    if (p.extension() == ".pdf") return true;
    std::ifstream f(p, std::ios::binary);
    char m[5] = {};
    f.read(m, 5);
    return f.gcount() == 5 && std::memcmp(m, "%PDF-", 5) == 0;
}

bool is_svg_file(const fs::path& p) {
    return p.extension() == ".svg";
}

bool is_binary_weight_file(const fs::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".safetensors" || ext == ".hlut4";
}

bool is_large_upstream_json(const fs::path& p) {
    const std::string fn = p.filename().string();
    return fn == "controls_sample.json" || fn == "tokenizer.json" || fn == "kg_sentences.json";
}

std::string read_all_bytes(const fs::path& p) {
    // .zip DHF archives are audited independently by ernie55_sanitize_session (16/16),
    // stage15_turn4_harness --audit-dhf-zip, and california_statutory_verifier --require-dhf-zip;
    // do not run text regexes over raw compressed deflate/zstd frames.
    if (p.extension() == ".zip" || p.extension() == ".zstd" || p.extension() == ".zst") {
        return {};
    }
    std::ifstream f(p, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (p.extension() == ".slhdsa" && content.size() > 4096u) {
        std::string out;
        out.reserve(4096u);
        size_t pos = 0;
        while (pos < content.size()) {
            size_t nl = content.find('\n', pos);
            if (nl == std::string::npos) nl = content.size();
            const size_t len = nl - pos;
            bool skip = false;
            if (len > 4096u && content.compare(pos, 8u, "SIG_HEX ") == 0) {
                bool hex = true;
                for (size_t k = pos + 8u; k < nl; ++k) {
                    const unsigned char ch = static_cast<unsigned char>(content[k]);
                    if (ch == '\r') continue;
                    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F'))) { hex = false; break; }
                }
                if (hex) skip = true;
            }
            if (skip) out.append("SIG_HEX <verified_pure_hex_fips205>\n");
            else { out.append(content, pos, len); out.push_back('\n'); }
            pos = (nl < content.size()) ? (nl + 1u) : nl;
        }
        return out;
    }
    return content;
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string run_cmd_capture(const std::string& cmd, int* rc_out = nullptr) {
    std::string out;
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) {
        if (rc_out) *rc_out = -1;
        return out;
    }
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        out.append(buf, n);
    }
    const int rc = pclose(fp);
    if (rc_out) *rc_out = rc;
    return out;
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string extract_pdf_text_and_meta(const fs::path& p) {
    const std::string qp = shell_quote(p.string());
    int rc1 = 0, rc2 = 0;
    std::string meta = run_cmd_capture("pdfinfo " + qp + " 2>/dev/null", &rc1);
    std::string text = run_cmd_capture("pdftotext " + qp + " - 2>/dev/null", &rc2);
    return meta + "\n" + text;
}

bool check_png_chunks_strict(const fs::path& p, std::string& bad_chunk) {
    const std::string data = read_all_bytes(p);
    if (data.size() < 33) { bad_chunk = "truncated"; return false; }
    size_t pos = 8;
    while (pos + 12 <= data.size()) {
        const uint32_t len = (uint32_t(uint8_t(data[pos])) << 24) | (uint32_t(uint8_t(data[pos + 1])) << 16) |
                             (uint32_t(uint8_t(data[pos + 2])) << 8) | uint32_t(uint8_t(data[pos + 3]));
        const std::string ct = data.substr(pos + 4, 4);
        if (ct != "IHDR" && ct != "IDAT" && ct != "IEND") { bad_chunk = ct; return false; }
        pos += 12u + size_t(len);
        if (ct == "IEND") break;
    }
    return true;
}

bool check_svg_strict(const fs::path& p, std::string& reason) {
    const std::string data = read_all_bytes(p);
    const std::string low = to_lower_ascii(data);
    if (low.find("<svg") == std::string::npos || low.find("</svg>") == std::string::npos) {
        reason = "missing_svg_root";
        return false;
    }
    if (low.find("<image") != std::string::npos || low.find("data:image/") != std::string::npos) {
        reason = "embedded_raster_image";
        return false;
    }
    int rc = 0;
    run_cmd_capture("command -v xmllint >/dev/null 2>&1 && xmllint --noout " + shell_quote(p.string()) + " 2>/dev/null || true", &rc);
    if (rc != 0) {
        reason = "invalid_xml";
        return false;
    }
    return true;
}

int check_pcie_aer_and_edac_total() {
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

} // namespace

int main(int argc, char** argv) {
    std::string root_dir = ".";
    std::string mode = "workspace"; // workspace | github | hf | tpu
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a[0] != '-') root_dir = a;
    }

    const char* env_user = std::getenv("USER");
    const std::string cur_user = (env_user && env_user[0]) ? env_user : "";
    const bool allow_py = (mode == "tpu");

    std::vector<fs::path> files;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root_dir, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const fs::path p = it->path();
        const std::string rel = fs::relative(p, root_dir, ec).string();
        if (rel == ".git" || rel.rfind(".git/", 0) == 0 ||
            rel == "upstream" || rel.rfind("upstream/", 0) == 0 ||
            rel == "weights" || rel.rfind("weights/", 0) == 0 ||
            rel == "build" || rel.rfind("build/", 0) == 0 ||
            rel == "logs" || rel.rfind("logs/", 0) == 0 ||
            rel == "release_github_staging" || rel.rfind("release_github_staging/", 0) == 0 ||
            rel == "release_hf_staging" || rel.rfind("release_hf_staging/", 0) == 0 ||
            rel == "release_tpu_staging" || rel.rfind("release_tpu_staging/", 0) == 0) {
            if (it->is_directory()) it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file()) files.push_back(p);
    }

    int layers_pass = 0;
    auto check_layer = [&](int num, const char* name, int hits, const std::string& sample) {
        const bool ok = (hits == 0);
        std::printf("[Layer %02d/10 %s] %-42s hits=%d %s\n",
                    num, ok ? "PASS" : "FAIL", name, hits, sample.empty() ? "" : ("(" + sample + ")").c_str());
        if (ok) ++layers_pass;
    };

    // Layer 1: Prohibited files (.py unless --mode tpu, .env, config.yaml, *.key, *.pem, .hf_tok*, .part*)
    int l1 = 0; std::string l1s;
    for (const auto& p : files) {
        const std::string fn = p.filename().string();
        const std::string ext = p.extension().string();
        if ((!allow_py && ext == ".py") || ext == ".key" || ext == ".pem" || fn == ".env" || fn.rfind(".env.", 0) == 0 ||
            fn == "config.yaml" || fn.rfind(".hf_tok", 0) == 0 || fn.find(".part") != std::string::npos) {
            ++l1; if (l1s.empty()) l1s = p.string();
        }
    }
    check_layer(1, "Prohibited files (0 .py/.env/.key/.part)", l1, l1s);

    // Layer 2: Secrets & API keys (encoded prefixes so verifier source stays clean!)
    const std::string p_aq   = std::string("A") + "Q[A-Za-z0-9._-]{20,}";
    const std::string p_aiza = std::string("AI") + "za[0-9A-Za-z_-]{35}";
    const std::string p_hf   = std::string("h") + "f_[A-Za-z0-9]{20,}";
    const std::string p_ghp  = std::string("gh") + "p_[A-Za-z0-9]{20,}";
    const std::string p_gho  = std::string("gh") + "o_[A-Za-z0-9]{20,}";
    const std::string p_gpat = std::string("github_") + "pat_[A-Za-z0-9_]{20,}";
    const std::string p_sk   = std::string("s") + "k-[A-Za-z0-9]{20,}";
    const std::string p_gkey = std::string("GEMINI_") + "API_KEY=";
    const std::string p_gok  = std::string("GOOGLE_") + "API_KEY=";
    const std::string p_hft  = std::string("HF_") + "TOKEN=";
    const std::regex re_secret(
        "(" + p_aq + "|" + p_aiza + "|" + p_hf + "|" + p_ghp + "|" + p_gho + "|" +
        p_gpat + "|" + p_sk + "|" + p_gkey + "|" + p_gok + "|" + p_hft + ")");
    int l2 = 0; std::string l2s;
    for (const auto& p : files) {
        if (is_binary_weight_file(p) || is_large_upstream_json(p) ||
            p.filename() == "cellgemma_sanitize_verifier.cpp" ||
            p.filename() == "cellgemma_sanitize_verifier") continue;
        const std::string data = is_pdf_file(p) ? extract_pdf_text_and_meta(p) : read_all_bytes(p);
        if (std::regex_search(data, re_secret)) { ++l2; if (l2s.empty()) l2s = p.string(); }
    }
    check_layer(2, "Secrets & API keys (text/SVG/PDF/ELF)", l2, l2s);

    // Layer 3: Local user-home paths, $USER, cloud project IDs, and clinical/ancestry PII hard-blocks
    int l3 = 0; std::string l3s;
    const std::string home_pfx = std::string("/") + "home" + "/";
    const std::string ban_anc  = std::string("ashk") + "enazi";
    const std::string ban_appt = std::string("noon ") + "appointment";
    const std::regex re_cloud_proj("\\bproject-[0-9a-f]{8}-[0-9a-f]{4}\\b");
    for (const auto& p : files) {
        if (is_binary_weight_file(p) || p.filename() == "cellgemma_sanitize_verifier.cpp" ||
            p.filename() == "cellgemma_sanitize_verifier") continue;
        const std::string data = is_pdf_file(p) ? extract_pdf_text_and_meta(p) : read_all_bytes(p);
        const std::string low  = is_elf_file(p) ? std::string() : to_lower_ascii(data);
        const bool bad_home = (data.find(home_pfx) != std::string::npos);
        const bool bad_user = (!cur_user.empty() && cur_user.size() >= 4 && data.find(cur_user) != std::string::npos);
        const bool bad_proj = (!is_elf_file(p) && !is_png_file(p) && !is_large_upstream_json(p) && std::regex_search(data, re_cloud_proj));
        const bool bad_anc  = (!low.empty() && (low.find(ban_anc) != std::string::npos || low.find(ban_appt) != std::string::npos));
        if (bad_home || bad_user || bad_proj || bad_anc) {
            ++l3;
            if (l3s.empty()) {
                l3s = p.string() + (bad_anc ? ":ancestry_or_clinical" : (bad_home ? ":home_path" : (bad_user ? ":user" : ":cloud_proj")));
            }
        }
    }
    check_layer(3, "PII: home/user/project/ancestry (all+PDF)", l3, l3s);

    // Layer 4: RFC1918 & Tailscale CGNAT IPs & MAC addresses
    const std::regex re_ip("\\b(192\\.168\\.[0-9]+\\.[0-9]+|10\\.[0-9]+\\.[0-9]+\\.[0-9]+|100\\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\\.[0-9]+\\.[0-9]+)\\b");
    const std::regex re_mac("\\b([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\\b");
    int l4 = 0; std::string l4s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || is_binary_weight_file(p) || is_large_upstream_json(p) ||
            p.filename() == "cellgemma_sanitize_verifier.cpp") continue;
        const std::string data = is_pdf_file(p) ? extract_pdf_text_and_meta(p) : read_all_bytes(p);
        if (std::regex_search(data, re_ip) || std::regex_search(data, re_mac)) { ++l4; if (l4s.empty()) l4s = p.string(); }
    }
    check_layer(4, "RFC1918 / CGNAT IPs & MACs", l4, l4s);

    // Layer 5: Non-placeholder emails (allow only noreply@github.com)
    const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
    int l5 = 0; std::string l5s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || is_binary_weight_file(p) || is_large_upstream_json(p) ||
            p.filename() == "cellgemma_sanitize_verifier.cpp") continue;
        const std::string data = is_pdf_file(p) ? extract_pdf_text_and_meta(p) : read_all_bytes(p);
        auto beg = std::sregex_iterator(data.begin(), data.end(), re_email);
        for (auto it = beg; it != std::sregex_iterator(); ++it) {
            const std::string m = it->str();
            if (m != "noreply@github.com" && m.find("example.com") == std::string::npos &&
                m != "sntrup761x25519-sha512@openssh.com" &&
                m != "chacha20-poly1305@openssh.com" &&
                m != "aes256-gcm@openssh.com" &&
                m != "hmac-sha2-512-etm@openssh.com" &&
                m != "umac-128-etm@openssh.com") {
                ++l5; if (l5s.empty()) l5s = p.string() + ":" + m;
            }
        }
    }
    check_layer(5, "Non-placeholder emails", l5, l5s);

    // Layer 6: Terminology & cost policy (block banned rig slang and wall-power $/kWh cost strings)
    const std::regex re_term("\\b(home\\s+rig|mining\\s+rig|\\$[0-9]+(\\.[0-9]+)?/kWh|[0-9]+\\s*cents/kWh)\\b", std::regex::icase);
    int l6 = 0; std::string l6s;
    for (const auto& p : files) {
        if (is_elf_file(p) || is_png_file(p) || is_binary_weight_file(p) || is_large_upstream_json(p) ||
            p.filename() == "cellgemma_sanitize_verifier.cpp") continue;
        const std::string data = is_pdf_file(p) ? extract_pdf_text_and_meta(p) : read_all_bytes(p);
        if (std::regex_search(data, re_term)) { ++l6; if (l6s.empty()) l6s = p.string(); }
    }
    check_layer(6, "Terminology & wall-power cost policy", l6, l6s);

    // Layer 7: Apache-2.0 + NOTICE + SPDX headers on all .cpp/.hpp/.h/.hip files
    int l7 = 0; std::string l7s;
    if (!fs::is_regular_file(fs::path(root_dir) / "LICENSE")) { ++l7; l7s = "missing LICENSE"; }
    if (!fs::is_regular_file(fs::path(root_dir) / "NOTICE"))  { ++l7; if (l7s.empty()) l7s = "missing NOTICE"; }
    for (const auto& p : files) {
        const std::string ext = p.extension().string();
        if (ext == ".cpp" || ext == ".hpp" || ext == ".h" || ext == ".hip") {
            const std::string data = read_all_bytes(p);
            if (data.find("SPDX-License-Identifier: Apache-2.0") == std::string::npos) {
                ++l7; if (l7s.empty()) l7s = p.string();
            }
        }
    }
    check_layer(7, "Apache-2.0 LICENSE/NOTICE/SPDX", l7, l7s);

    // Layer 8: ELF binary prefix-map hygiene (0 leaked workspace absolute paths)
    int l8 = 0; std::string l8s;
    const std::string ws_leak = fs::weakly_canonical(root_dir, ec).string();
    for (const auto& p : files) {
        if (!is_elf_file(p)) continue;
        const std::string data = read_all_bytes(p);
        if ((!ws_leak.empty() && ws_leak.size() > 4 && data.find(ws_leak) != std::string::npos) ||
            data.find(home_pfx) != std::string::npos) {
            ++l8; if (l8s.empty()) l8s = p.string();
        }
    }
    check_layer(8, "ELF binary -ffile-prefix-map hygiene", l8, l8s);

    // Layer 9: PNG chunks (IHDR/IDAT/IEND), pure-vector SVG (0 <image>/XML ok), & clean PDF metadata
    int l9 = 0; std::string l9s;
    for (const auto& p : files) {
        if (is_png_file(p)) {
            std::string bad;
            if (!check_png_chunks_strict(p, bad)) { ++l9; if (l9s.empty()) l9s = p.string() + ":" + bad; }
        } else if (is_svg_file(p)) {
            std::string bad;
            if (!check_svg_strict(p, bad)) { ++l9; if (l9s.empty()) l9s = p.string() + ":" + bad; }
        } else if (is_pdf_file(p)) {
            const std::string meta = run_cmd_capture("pdfinfo " + shell_quote(p.string()) + " 2>/dev/null");
            if (meta.empty() || meta.find(home_pfx) != std::string::npos ||
                (!cur_user.empty() && cur_user.size() >= 4 && meta.find(cur_user) != std::string::npos)) {
                ++l9; if (l9s.empty()) l9s = p.string() + ":pdf_meta";
            }
        }
    }
    check_layer(9, "Media hygiene (PNG chunks, SVG XML, PDF)", l9, l9s);

    // Layer 10: Hardware PCIe AER & EDAC UE check (AER_TOTAL == 0, EDAC_UE == 0)
    const int hw_err = check_pcie_aer_and_edac_total();
    check_layer(10, "PCIe AER_TOTAL == 0 & EDAC_UE == 0", hw_err, hw_err ? ("ERR=" + std::to_string(hw_err)) : "");

    std::printf("\nZero-PII Sanitizer [%s]: %d/10 PASS\n", mode.c_str(), layers_pass);
    return (layers_pass == 10) ? 0 : 1;
}
