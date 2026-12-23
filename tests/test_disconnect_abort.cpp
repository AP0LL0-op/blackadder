// test_disconnect_abort.cpp — Deterministic loopback TCP tests for BLACKADDER v2.3.3
// client-disconnect abort, broken-pipe write handling, ScopedCancelProbe,
// post-cancel KV recovery policy, and HttpSlotGuard slot hygiene.
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "server/http_server.hpp"

using namespace orochi;

static int g_tests = 0;

static void check(bool cond, const char* msg) {
    ++g_tests;
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

struct LoopbackPair {
    oro_sock_t server_fd = ORO_INVALID_SOCK;
    oro_sock_t client_fd = ORO_INVALID_SOCK;
    ~LoopbackPair() {
        if (server_fd != ORO_INVALID_SOCK) oro_close_sock(server_fd);
        if (client_fd != ORO_INVALID_SOCK) oro_close_sock(client_fd);
    }
};

static LoopbackPair make_loopback_pair() {
    LoopbackPair p;
    oro_sock_t ls = ::socket(AF_INET, SOCK_STREAM, 0);
    check(ls >= 0, "listen socket created");
    int opt = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    check(::bind(ls, (sockaddr*)&addr, sizeof(addr)) == 0, "bind ephemeral loopback port");
    socklen_t alen = sizeof(addr);
    check(::getsockname(ls, (sockaddr*)&addr, &alen) == 0, "getsockname loopback port");
    check(::listen(ls, 1) == 0, "listen loopback");

    p.client_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    check(p.client_fd >= 0, "client socket created");
    check(::connect(p.client_fd, (sockaddr*)&addr, sizeof(addr)) == 0, "client connect loopback");

    p.server_fd = ::accept(ls, nullptr, nullptr);
    check(p.server_fd >= 0, "server accept loopback");
    oro_close_sock(ls);
    int nd = 1;
    setsockopt(p.server_fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    setsockopt(p.client_fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    return p;
}

static void close_with_rst(oro_sock_t& fd) {
    if (fd == ORO_INVALID_SOCK) return;
    struct linger lg{1, 0};
    setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    oro_close_sock(fd);
    fd = ORO_INVALID_SOCK;
}

static void wait_until_disconnected(oro_sock_t server_fd, int max_ms = 500) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (oro_client_disconnected(server_fd)) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

static void test_disconnect_detection_matrix() {
    check(oro_client_disconnected(ORO_INVALID_SOCK), "invalid socket reports disconnected");

    // 1. Live idle client
    {
        auto lp = make_loopback_pair();
        check(!oro_client_disconnected(lp.server_fd), "live idle socket not disconnected");

        // 2. Live client with unread extra byte still open
        const char extra = 'X';
        check(::send(lp.client_fd, &extra, 1, ORO_SEND_FLAGS) == 1, "send extra byte");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(!oro_client_disconnected(lp.server_fd), "live socket with unread byte not disconnected");

        // 3. Graceful close WITH unread trailing byte still in server recv queue (POLLRDHUP catches this!)
        oro_close_sock(lp.client_fd);
        lp.client_fd = ORO_INVALID_SOCK;
        wait_until_disconnected(lp.server_fd);
        check(oro_client_disconnected(lp.server_fd),
              "graceful close with unread byte detected as disconnected (POLLRDHUP)");
    }

    // 4. Clean graceful close (TCP FIN)
    {
        auto lp = make_loopback_pair();
        check(!oro_client_disconnected(lp.server_fd), "live socket before FIN");
        oro_close_sock(lp.client_fd);
        lp.client_fd = ORO_INVALID_SOCK;
        wait_until_disconnected(lp.server_fd);
        check(oro_client_disconnected(lp.server_fd), "graceful FIN detected as disconnected");
    }

    // 5. Abrupt close (TCP RST via SO_LINGER {1,0})
    {
        auto lp = make_loopback_pair();
        check(!oro_client_disconnected(lp.server_fd), "live socket before RST");
        close_with_rst(lp.client_fd);
        wait_until_disconnected(lp.server_fd);
        check(oro_client_disconnected(lp.server_fd), "abrupt RST detected as disconnected");
    }

    // 6. Shutdown flag forces abort even on a live socket
    {
        auto lp = make_loopback_pair();
        orochi::bouncer::reset_shutdown_for_test();
        check(!oro_should_abort_request(lp.server_fd), "live socket with no shutdown does not abort");
        orochi::bouncer::request_shutdown_for_test(SIGTERM);
        check(oro_should_abort_request(lp.server_fd), "shutdown flag forces abort on live socket");
        orochi::bouncer::reset_shutdown_for_test();
        check(!oro_should_abort_request(lp.server_fd), "abort clears after shutdown reset");
    }
}

static void test_broken_pipe_send_all() {
    check(!send_all(ORO_INVALID_SOCK, "hi", 2), "send_all rejects invalid socket");

    // Verify MSG_NOSIGNAL prevents SIGPIPE even if SIGPIPE handler is default.
    struct sigaction prev_sa{};
    struct sigaction dfl_sa{};
    dfl_sa.sa_handler = SIG_DFL;
    sigemptyset(&dfl_sa.sa_mask);
    sigaction(SIGPIPE, &dfl_sa, &prev_sa);

    {
        auto lp = make_loopback_pair();
        close_with_rst(lp.client_fd);
        wait_until_disconnected(lp.server_fd);
        std::string payload(1024, 'A');
        check(!send_all(lp.server_fd, payload.data(), payload.size()),
              "send_all returns false on RST without raising SIGPIPE");
    }

    {
        auto lp = make_loopback_pair();
        oro_close_sock(lp.client_fd);
        lp.client_fd = ORO_INVALID_SOCK;
        wait_until_disconnected(lp.server_fd);
        // First write elicits RST; subsequent writes must fail with EPIPE and never raise SIGPIPE.
        std::string chunk(65536, 'B');
        bool failed = false;
        for (int i = 0; i < 64; ++i) {
            if (!send_all(lp.server_fd, chunk.data(), chunk.size())) { failed = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check(failed, "send_all detects broken pipe after peer FIN without SIGPIPE");
    }

    sigaction(SIGPIPE, &prev_sa, nullptr);
}

static void test_cancel_kv_policy_and_slot_guard() {
    ModelConfig dense;
    dense.num_hidden_layers = 4;
    dense.sliding_window = 2048;
    dense.layer_is_sliding = {1, 1, 1, 0};
    std::vector<uint32_t> slots = {4096u, 4096u, 4096u, 262144u};

    // Prefill: dense SWA safe within slack (attempted_end accounts for partial batch!)
    check(decide_cancel_kv_action(dense, slots, false, false, true, true, 10000u, 10512u) ==
              CancelKvAction::PreserveSwaPrefix,
          "dense prefill partial abort within SWA slack preserves prefix");
    // Prefill: dense SWA exceeding slack MUST reset (e.g. written_end=10512 was safe, attempted_end=12100 is NOT)
    check(decide_cancel_kv_action(dense, slots, false, false, true, true, 10000u, 12100u) ==
              CancelKvAction::FullResetKeepCkpts,
          "dense prefill partial abort exceeding SWA slack forces reset");
    // Prefill: KV Vault active forces reset even on dense model
    check(decide_cancel_kv_action(dense, slots, true, false, true, false, 10000u, 10000u) ==
              CancelKvAction::FullResetKeepCkpts,
          "kv_vault active forces reset on prefill cancel");
    // Prefill: Nemotron-H Mamba-2 forces reset keeping checkpoint ring
    ModelConfig nh = dense;
    nh.has_mamba2 = true;
    check(decide_cancel_kv_action(nh, slots, false, false, true, false, 10000u, 10000u) ==
              CancelKvAction::FullResetKeepCkpts,
          "nemotron-h mamba2 prefill cancel resets keeping checkpoints");

    // Decode between complete steps on non-MM preserves completed KV prefix (clears recent_toks + prompt cache)
    check(decide_cancel_kv_action(nh, slots, false, false, false, false, 10000u, 10042u) ==
              CancelKvAction::PreserveCompleted,
          "decode cancel between complete steps preserves valid KV prefix");
    // Decode aborted mid-layer (partial_step_abort=true) forces reset keeping checkpoints
    check(decide_cancel_kv_action(nh, slots, false, false, false, true, 10000u, 10042u) ==
              CancelKvAction::FullResetKeepCkpts,
          "decode partial mid-layer abort forces reset keeping checkpoints");
    // Multimodal abort always drops checkpoints
    check(decide_cancel_kv_action(dense, slots, false, true, false, false, 0u, 100u) ==
              CancelKvAction::FullResetDropCkpts,
          "multimodal abort always drops checkpoints");
    check(decide_cancel_kv_action(nh, slots, false, true, true, false, 0u, 100u) ==
              CancelKvAction::FullResetDropCkpts,
          "multimodal prefill abort always drops checkpoints");

    // HttpSlotGuard lifecycle + cleanup on early return
    BgJobState bg;
    std::atomic<bool> eng_cancel{true};
    {
        HttpSlotGuard sg(bg, eng_cancel, 77u);
        check(bg.http_busy.load(), "slot guard marks http_busy true");
        check(bg.http_job_id.load() == 77u, "slot guard sets http_job_id");
        check(!eng_cancel.load(), "slot guard clears stale eng_cancel on entry");
        bg.http_n_decoded.store(19);
        eng_cancel.store(true);
    }
    check(!bg.http_busy.load(), "slot guard clears http_busy on exit");
    check(bg.http_n_decoded.load() == 0, "slot guard clears http_n_decoded on exit");
    check(!eng_cancel.load(), "slot guard clears eng_cancel on exit");

    // Stale bg.cancel_req == true (from idle /api/stop, /api/reset_cache, or /api/switch) must not poison HTTP slot probe
    auto lp = make_loopback_pair();
    bg.cancel_req.store(true);
    SockCancelProbeCtx http_ctx{lp.server_fd, nullptr};
    {
        HttpSlotGuard sg(bg, eng_cancel, 78u);
        DenseVulkanEngine::ScopedCancelProbe g_http(sock_cancel_probe_cb, &http_ctx);
        check(!sock_cancel_probe_cb(&http_ctx), "HTTP slot probe ignores stale bg.cancel_req=true");
        check(!eng_cancel.load(), "HTTP eng_cancel stays clear when bg.cancel_req=true");
    }
    bg.cancel_req.store(false);

    // ScopedCancelProbe nesting + extra_cancel (bg.cancel_req for bg_worker)
    std::atomic<bool> extra{false};
    SockCancelProbeCtx ctx1{lp.server_fd, &extra};
    check(DenseVulkanEngine::cancel_probe_slot().fn == nullptr, "probe initially null");
    {
        DenseVulkanEngine::ScopedCancelProbe g1(sock_cancel_probe_cb, &ctx1);
        check(DenseVulkanEngine::cancel_probe_slot().fn == sock_cancel_probe_cb, "outer probe installed");
        check(!sock_cancel_probe_cb(&ctx1), "live probe false when extra=false");
        extra.store(true);
        check(sock_cancel_probe_cb(&ctx1), "probe true when extra_cancel=true");
        extra.store(false);
        {
            SockCancelProbeCtx ctx2{ORO_INVALID_SOCK, nullptr};
            DenseVulkanEngine::ScopedCancelProbe g2(sock_cancel_probe_cb, &ctx2);
            check(DenseVulkanEngine::cancel_probe_slot().ctx == &ctx2, "inner probe overrides outer");
            check(sock_cancel_probe_cb(&ctx2), "invalid sock inner probe true");
        }
        check(DenseVulkanEngine::cancel_probe_slot().ctx == &ctx1, "outer probe restored after inner exit");
    }
    check(DenseVulkanEngine::cancel_probe_slot().fn == nullptr, "probe restored to null after outer exit");
}

static void test_mid_prefill_abort_via_probe() {
    auto lp = make_loopback_pair();
    BgJobState bg;
    std::atomic<bool> cancel_flag{false};
    ModelConfig nh;
    nh.num_hidden_layers = 52;
    nh.has_mamba2 = true;
    std::vector<uint32_t> slots(52, 262144u);

    std::atomic<int> layers_run{0};
    std::atomic<int> chunks_run{0};
    std::atomic<bool> reset_called{false};

    // Client disconnects after 25ms during simulated long Nemotron-H prefill.
    std::thread client_thr([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        oro_close_sock(lp.client_fd);
        lp.client_fd = ORO_INVALID_SOCK;
    });

    {
        HttpSlotGuard sg(bg, cancel_flag, 101u);
        SockCancelProbeCtx pctx{lp.server_fd, nullptr};
        DenseVulkanEngine::ScopedCancelProbe pg(sock_cancel_probe_cb, &pctx);

        auto probe_check = [&]() -> bool {
            if (cancel_flag.load(std::memory_order_relaxed)) return true;
            auto slot = DenseVulkanEngine::cancel_probe_slot();
            if (slot.fn && slot.fn(slot.ctx)) {
                cancel_flag.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };

        bool cancelled = false;
        for (int ch = 0; ch < 64 && !cancelled; ++ch) {
            if (oro_should_abort_request(lp.server_fd)) { cancelled = true; break; }
            chunks_run.fetch_add(1);
            for (int li = 0; li < nh.num_hidden_layers; ++li) {
                if (probe_check()) { cancelled = true; break; }
                layers_run.fetch_add(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        check(cancelled, "mid-prefill loop aborted promptly on client disconnect");
        check(cancel_flag.load(), "mid-prefill cancel_requested flag latched");
        auto act = decide_cancel_kv_action(nh, slots, false, false, true, cancel_flag.load(), 0u, (size_t)chunks_run.load() * 128u);
        check(act == CancelKvAction::FullResetKeepCkpts, "mid-prefill abort triggers FullResetKeepCkpts");
        reset_called.store(true);
    }
    client_thr.join();

    check(reset_called.load(), "cleanup executed");
    check(layers_run.load() < 500, "prefill aborted far before all 3328 layer steps");
    check(!bg.http_busy.load(), "slot released after mid-prefill abort");
    check(!cancel_flag.load(), "cancel flag cleared after mid-prefill abort");
}

static void test_mid_stream_tool_buffering_and_broken_pipe_recovery() {
    BgJobState bg;
    std::atomic<bool> cancel_flag{false};
    ModelConfig nh;
    nh.num_hidden_layers = 52;
    nh.has_mamba2 = true;
    std::vector<uint32_t> slots(52, 262144u);

    // Case A: Client disconnects while server emits 0 SSE bytes (buffering multi-token <tool_call>)
    {
        auto lp = make_loopback_pair();
        const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        check(send_all(lp.server_fd, hdr.data(), hdr.size()), "send SSE hdr (silent buffer case)");

        std::thread client_thr([&]() {
            char buf[256];
            ssize_t n = ::recv(lp.client_fd, buf, sizeof(buf), 0);
            check(n > 0, "client received SSE header");
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            oro_close_sock(lp.client_fd);
            lp.client_fd = ORO_INVALID_SOCK;
        });

        int toks_gen = 0;
        bool alive = true;
        {
            HttpSlotGuard sg(bg, cancel_flag, 201u);
            for (int k = 0; k < 2000; ++k) {
                if (oro_should_abort_request(lp.server_fd)) { alive = false; break; }
                toks_gen++;
                bg.http_n_decoded.store(toks_gen);
                // Simulate <tool_call> buffering: 0 bytes written to socket.
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            check(!alive, "silent-buffer SSE loop detected disconnect without writing bytes");
            check(decide_cancel_kv_action(nh, slots, false, false, false, cancel_flag.load(), 100u, 100u + (size_t)toks_gen) ==
                      CancelKvAction::PreserveCompleted,
                  "clean between-step SSE abort preserves completed KV state");
        }
        client_thr.join();
        check(toks_gen < 250, "silent-buffer SSE loop stopped immediately (not all 2000 tokens)");
        check(!bg.http_busy.load(), "slot released after silent-buffer SSE disconnect");
    }

    // Case B: Client closes with RST mid-stream -> broken-pipe write abort, then next request succeeds!
    {
        auto lp = make_loopback_pair();
        const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        check(send_all(lp.server_fd, hdr.data(), hdr.size()), "send SSE hdr (broken-pipe case)");

        std::thread client_thr([&]() {
            char buf[4096];
            ssize_t n = ::recv(lp.client_fd, buf, sizeof(buf), 0);
            check(n > 0, "client received initial SSE data");
            close_with_rst(lp.client_fd);
        });

        int toks_sent = 0;
        bool alive = true;
        {
            HttpSlotGuard sg(bg, cancel_flag, 202u);
            std::string ev = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + std::string(4096, 'z') + "\"}}]}\n\n";
            for (int k = 0; k < 2000; ++k) {
                if (oro_should_abort_request(lp.server_fd)) { alive = false; break; }
                toks_sent++;
                bg.http_n_decoded.store(toks_sent);
                if (!send_all(lp.server_fd, ev.data(), ev.size())) { alive = false; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        client_thr.join();
        check(!alive, "broken-pipe SSE loop aborted cleanly");
        check(toks_sent < 250, "broken-pipe SSE loop stopped immediately");
        check(!bg.http_busy.load(), "slot released after broken-pipe SSE abort");

        // Follow-up request on the same slot state must succeed cleanly
        auto lp2 = make_loopback_pair();
        const std::string ok_resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK";
        {
            HttpSlotGuard sg(bg, cancel_flag, 203u);
            check(!oro_should_abort_request(lp2.server_fd), "follow-up client is live");
            check(send_all(lp2.server_fd, ok_resp.data(), ok_resp.size()), "follow-up reply sent cleanly");
        }
        char rbuf[128]{};
        ssize_t rn = ::recv(lp2.client_fd, rbuf, sizeof(rbuf) - 1, 0);
        check(rn > 0 && std::string(rbuf, (size_t)rn).find("OK") != std::string::npos,
              "follow-up request received intact OK reply after prior abort");
        check(!bg.http_busy.load(), "slot idle after follow-up request");
    }

    // Case C: Non-streaming mid-decode disconnect stops immediately
    {
        auto lp = make_loopback_pair();
        std::thread client_thr([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            oro_close_sock(lp.client_fd);
            lp.client_fd = ORO_INVALID_SOCK;
        });

        int toks_gen = 0;
        bool alive = true;
        {
            HttpSlotGuard sg(bg, cancel_flag, 204u);
            for (int k = 0; k < 2000; ++k) {
                if (oro_should_abort_request(lp.server_fd)) { alive = false; break; }
                toks_gen++;
                bg.http_n_decoded.store(toks_gen);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
        client_thr.join();
        check(!alive, "non-streaming decode loop detected disconnect");
        check(toks_gen < 250, "non-streaming decode loop stopped immediately");
        check(!bg.http_busy.load(), "slot released after non-streaming disconnect");
    }
}

int main() {
    test_disconnect_detection_matrix();
    test_broken_pipe_send_all();
    test_cancel_kv_policy_and_slot_guard();
    test_mid_prefill_abort_via_probe();
    test_mid_stream_tool_buffering_and_broken_pipe_recovery();
    printf("[PASS] test_disconnect_abort: %d/%d assertions passed!\n", g_tests, g_tests);
    return 0;
}
