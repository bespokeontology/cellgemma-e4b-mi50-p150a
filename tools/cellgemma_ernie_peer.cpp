// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Persistent :3081 Harness Co-Engineering Client for Baidu ERNIE 5.5 Flash Preview.
// Drives one continuous unbroken :3081 session (reasoningEffort=high, full read/edit/write/bash tool agency).
#include "../src/cg_json.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace cellgemma;

namespace {

struct HttpResp {
    int status = 0;
    std::string body;
};

HttpResp http_post_json(int port, const std::string& path, const std::string& body, int timeout_sec = 120) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket failed");
    timeval tv{timeout_sec, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return {0, ""};
    }
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Origin: http://127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n" << body;
    const std::string s = req.str();
    size_t sent = 0;
    while (sent < s.size()) {
        const ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) { ::close(fd); return {0, ""}; }
        sent += size_t(n);
    }
    std::string raw;
    char buf[8192];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, size_t(n));
    }
    ::close(fd);
    HttpResp r;
    const size_t sp1 = raw.find(' ');
    if (sp1 != std::string::npos) r.status = std::atoi(raw.c_str() + sp1 + 1);
    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) return r;
    std::string hdr = raw.substr(0, he);
    std::string b = raw.substr(he + 4);
    if (hdr.find("Transfer-Encoding: chunked") != std::string::npos ||
        hdr.find("transfer-encoding: chunked") != std::string::npos) {
        std::string dec;
        size_t p = 0;
        while (p < b.size()) {
            const size_t eol = b.find("\r\n", p);
            if (eol == std::string::npos) break;
            const size_t clen = std::strtoull(b.substr(p, eol - p).c_str(), nullptr, 16);
            p = eol + 2;
            if (clen == 0 || p + clen > b.size()) break;
            dec.append(b, p, clen);
            p += clen + 2;
        }
        r.body = std::move(dec);
    } else {
        r.body = std::move(b);
    }
    return r;
}

JsonValue dsh_rpc(int port, const std::string& method, const JsonValue& payload, uint64_t& seq) {
    JsonValue env = JsonValue::object();
    env["type"] = "client-request";
    env["rpcId"] = "cg-" + std::to_string(++seq);
    env["method"] = method;
    env["payload"] = payload;
    const auto resp = http_post_json(port, "/api/" + method, env.dumps_compact(), 120);
    if (resp.status != 200) {
        throw std::runtime_error("DSH RPC " + method + " HTTP " + std::to_string(resp.status) + ": " + resp.body);
    }
    const auto j = JsonParser::parse(resp.body);
    if (!j.has("result") || !j.at("result").has("ok") || !j.at("result").at("ok").as_bool()) {
        throw std::runtime_error("DSH RPC " + method + " failed: " + resp.body);
    }
    return j.at("result").has("value") ? j.at("result").at("value") : JsonValue::object();
}

} // namespace

int main(int argc, char** argv) {
    int dsh_port = 3081;
    std::string cwd = ".";
    std::string session_id = "";
    std::string title = "CellGemma-E4B Co-Engineering & Kolmogorov Mathematical Audit";
    std::string provider = "ernie-5.5-flash-preview-hlut4-1m";
    std::string model = "ERNIE-5.5-Flash-Preview-WHT128-HLUT4";
    std::string prompt_file = "";
    std::string out_file = "";
    int max_wait_s = 1800;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) dsh_port = std::atoi(argv[++i]);
        else if (a == "--cwd" && i + 1 < argc) cwd = argv[++i];
        else if (a == "--session-id" && i + 1 < argc) session_id = argv[++i];
        else if (a == "--title" && i + 1 < argc) title = argv[++i];
        else if (a == "--provider" && i + 1 < argc) provider = argv[++i];
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_file = argv[++i];
        else if (a == "--max-wait" && i + 1 < argc) max_wait_s = std::atoi(argv[++i]);
    }

    uint64_t seq = 0;
    if (session_id.empty()) {
        JsonValue cp = JsonValue::object();
        cp["cwd"] = cwd;
        cp["agentPreset"] = "standard";
        const auto cr = dsh_rpc(dsh_port, "session.create", cp, seq);
        session_id = cr.at("sessionId").as_string();

        JsonValue rp = JsonValue::object();
        rp["sessionId"] = session_id;
        rp["title"] = title;
        (void)dsh_rpc(dsh_port, "session.rename", rp, seq);

        JsonValue mp = JsonValue::object();
        mp["sessionId"] = session_id;
        mp["provider"] = provider;
        mp["model"] = model;
        mp["reasoningEffort"] = "high";
        (void)dsh_rpc(dsh_port, "session.selectModel", mp, seq);
        std::printf("SESSION_ID=%s\n", session_id.c_str());
        std::printf("SESSION_URL=http://127.0.0.1:%d/?session=%s\n", dsh_port, session_id.c_str());
        std::fflush(stdout);
    }

    if (prompt_file.empty()) return 0;

    std::ifstream pf(prompt_file, std::ios::binary);
    if (!pf) { std::fprintf(stderr, "Cannot open prompt file: %s\n", prompt_file.c_str()); return 1; }
    const std::string prompt_text((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());

    const auto t0 = std::chrono::steady_clock::now();
    JsonValue part = JsonValue::object();
    part["type"] = "text";
    part["text"] = prompt_text;
    JsonValue content = JsonValue::array();
    content.arr_val.push_back(std::move(part));

    JsonValue pp = JsonValue::object();
    pp["sessionId"] = session_id;
    pp["mode"] = "queue";
    pp["content"] = std::move(content);
    (void)dsh_rpc(dsh_port, "session.prompt", pp, seq);

    bool saw_running = false;
    int tool_calls = 0;
    std::string last_text;
    for (int w = 0; w < max_wait_s; ++w) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        bool running = false;
        const auto lst = dsh_rpc(dsh_port, "session.list", JsonValue::object(), seq);
        if (lst.has("items") && lst.at("items").is_array()) {
            for (const auto& it : lst.at("items").arr_val) {
                if (it.has("sessionId") && it.at("sessionId").as_string() == session_id) {
                    running = it.has("running") && it.at("running").as_bool();
                    break;
                }
            }
        }
        if (running) saw_running = true;
        if (!running && (saw_running || w >= 3)) break;
    }

    JsonValue hp = JsonValue::object();
    hp["sessionId"] = session_id;
    hp["maxMessages"] = 200;
    const auto hist = dsh_rpc(dsh_port, "session.history", hp, seq);
    if (hist.has("events") && hist.at("events").is_array()) {
        for (const auto& entry : hist.at("events").arr_val) {
            if (!entry.has("event")) continue;
            const auto& ev = entry.at("event");
            const std::string ty = ev.has("type") ? ev.at("type").as_string() : "";
            if (ty == "tool/call") ++tool_calls;
            else if (ty == "assistant/message" && ev.has("data") && ev.at("data").has("message") &&
                     ev.at("data").at("message").has("content") && ev.at("data").at("message").at("content").is_array()) {
                std::string txt;
                for (const auto& blk : ev.at("data").at("message").at("content").arr_val) {
                    if (blk.has("type") && blk.at("type").as_string() == "text" && blk.has("text")) {
                        txt += blk.at("text").as_string();
                    }
                }
                if (!txt.empty()) last_text = txt;
            }
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_file.empty()) {
        std::ofstream of(out_file, std::ios::binary | std::ios::trunc);
        of << last_text << "\n";
    }
    std::printf("[ERNIE-PEER] session=%s wall=%.1f s total_tool_calls=%d response_bytes=%zu\n",
                session_id.c_str(), secs, tool_calls, last_text.size());
    std::printf("%s\n", last_text.substr(0, std::min<size_t>(2000u, last_text.size())).c_str());
    return 0;
}
