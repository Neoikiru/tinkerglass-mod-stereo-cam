/*
 * main.c — bin/stereo_cam: TCP server + 100 Hz core.hub IMU subscriber +
 * dji_media_server hook injector for synced stereo camera + IMU streaming.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "inject.h"
#include "stereo_wire.h"
#include "tg_contract.h"
#include "tg_hub.h"
#include "tg_status.h"

static volatile sig_atomic_t g_stop;
static pthread_mutex_t g_tx_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_client_fd = -1;
static char g_run_dir[256];
static char g_ipc_path[256];
static char g_ctrl_path[256];
static char g_hook_so[256];
static stereo_ctrl_t *g_ctrl;
static pid_t g_armed_pid;
static int g_hide_fd = -1;

static void get_run_root(char *out, size_t n) {
    const char *root = getenv("TG_RUN_ROOT");
    if (root && *root) { snprintf(out, n, "%s", root); return; }
    snprintf(out, n, "%s", g_run_dir);
    char *sl = strrchr(out, '/');
    if (sl && sl != out) *sl = '\0';
}

/* Acquire core.display gui_hide lease (hides DJI "cannot connect to air unit" popup) */
static void gui_hide_begin(void) {
    if (g_hide_fd >= 0) return;
    char root[256], p_hide[300], p_ack[300];
    get_run_root(root, sizeof root);
    snprintf(p_hide, sizeof p_hide, "%s/%s", root, TG_FILE_GUI_HIDE);
    snprintf(p_ack,  sizeof p_ack,  "%s/%s", root, TG_FILE_GUI_HIDDEN);

    int fd = -1;
    for (int tries = 0; tries < 5; tries++) {
        fd = open(p_hide, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
        if (fd < 0) return;
        if (flock(fd, LOCK_EX | LOCK_NB) < 0) { close(fd); fd = -1; usleep(20000); continue; }
        struct stat st1, st2;
        if (fstat(fd, &st1) == 0 && stat(p_hide, &st2) == 0 && st1.st_ino == st2.st_ino) break;
        close(fd); fd = -1;
    }
    if (fd < 0) return;
    char b[64];
    int n = snprintf(b, sizeof b, "%d alpha=0 keys=", (int)getpid());
    memset(b + n, ' ', sizeof b - 1 - (size_t)n);
    b[sizeof b - 1] = '\n';
    if (ftruncate(fd, 0) == 0) (void)!pwrite(fd, b, sizeof b, 0);
    g_hide_fd = fd;
    for (int i = 0; i < 20 && access(p_ack, F_OK) != 0; i++) usleep(20000);
}

static void gui_hide_end(void) {
    if (g_hide_fd < 0) return;
    char root[256], p_hide[300];
    get_run_root(root, sizeof root);
    snprintf(p_hide, sizeof p_hide, "%s/%s", root, TG_FILE_GUI_HIDE);
    unlink(p_hide);
    close(g_hide_fd);
    g_hide_fd = -1;
}

static void on_sig(int sig) { (void)sig; g_stop = 1; }

static int send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static int send_record(const char tag[4], const void *body, uint32_t body_len) {
    uint8_t hdr[8];
    put_be32(hdr, 4u + body_len);
    memcpy(hdr + 4, tag, 4);
    pthread_mutex_lock(&g_tx_mu);
    int fd = g_client_fd;
    int rc = -1;
    if (fd >= 0) {
        rc = send_all(fd, hdr, 8);
        if (rc == 0 && body_len > 0) rc = send_all(fd, body, body_len);
    }
    pthread_mutex_unlock(&g_tx_mu);
    return rc;
}

static void write_status(const char *tone, const char *val, const char *detail) {
    char path[300], text[256];
    snprintf(path, sizeof path, "%s/" TG_HOME_STATUS, g_run_dir);
    int n = tg_status_self(text, sizeof text);
    if (n < 0 || (size_t)n >= sizeof text) return;
    snprintf(text + n, sizeof text - (size_t)n, "tone=%s\nvalue=%s\ndetail=%s\n", tone, val, detail);
    (void)tg_status_store(path, text);
}

static int ensure_media_server_armed(void) {
    pid_t pid = inject_find("dji_media_serve");
    if (pid <= 0) pid = inject_find("dji_media_server");
    if (pid <= 0) return -1;
    if (pid == g_armed_pid) return 0; /* Already armed — zero ptrace! */
    char arg[540], err[256];
    snprintf(arg, sizeof arg, "%s,%s", g_ctrl_path, g_ipc_path);
    long ret = 0;
    if (inject_call(pid, g_hook_so, "stereo_cam_arm", arg, 3000, &ret, err, sizeof err) != 0) {
        fprintf(stderr, "stereo_cam: inject failed: %s\n", err);
        return -1;
    }
    if (ret == 0) g_armed_pid = pid;
    return (int)ret;
}

static void set_capture(uint32_t active, uint32_t scale, uint32_t fps, uint32_t luma_only) {
    if (!g_ctrl) return;
    __atomic_store_n(&g_ctrl->scale, scale, __ATOMIC_RELAXED);
    __atomic_store_n(&g_ctrl->fps, fps, __ATOMIC_RELAXED);
    __atomic_store_n(&g_ctrl->luma_only, luma_only, __ATOMIC_RELAXED);
    __atomic_store_n(&g_ctrl->active, active, __ATOMIC_RELEASE);
}

/* Thread 1: subscribe to core.hub 100 Hz IMU and forward IMUS records while client is connected */
static void *imu_thread(void *arg) {
    (void)arg;
    tg_hub_welcome w;
    int st = 0;
    int hfd = tg_hub_open("stereo_cam", &w, &st);
    if (hfd < 0) {
        fprintf(stderr, "stereo_cam: core.hub unavailable (%s)\n", tg_hub_strerror(st));
        return NULL;
    }
    if (tg_hub_subscribe(hfd, TG_HUB_TOPIC_IMU) != TG_HUB_OK) {
        tg_hub_close(hfd);
        return NULL;
    }
    tg_hub_msg m;
    while (!g_stop) {
        int r = tg_hub_recv(hfd, &m, 100);
        if (r < 0) break;
        if (r == 0) continue;
        if (m.hdr.type == TG_HUB_SAMPLE && m.hdr.topic == TG_HUB_TOPIC_IMU) {
            /* Publish live 100 Hz IMU to ctrl.shm for 60 Hz on-device 3D HUD reprojection */
            if (g_ctrl) {
                uint32_t s = __atomic_load_n(&g_ctrl->imu_seq, __ATOMIC_RELAXED);
                __atomic_store_n(&g_ctrl->imu_seq, s + 1u, __ATOMIC_RELEASE);
                g_ctrl->imu_qw = m.u.imu.w;
                g_ctrl->imu_qx = m.u.imu.x;
                g_ctrl->imu_qy = m.u.imu.y;
                g_ctrl->imu_qz = m.u.imu.z;
                __atomic_store_n(&g_ctrl->imu_seq, s + 2u, __ATOMIC_RELEASE);
            }
            uint8_t b[STEREO_IMUS_BODY];
            put_be64(b + 0,  m.u.imu.t_us);
            put_be32(b + 8,  m.u.imu.mcu_t_us);
            put_be32(b + 12, m.hdr.seq);
            put_bef32(b + 16, m.u.imu.w);
            put_bef32(b + 20, m.u.imu.x);
            put_bef32(b + 24, m.u.imu.y);
            put_bef32(b + 28, m.u.imu.z);
            (void)send_record("IMUS", b, sizeof b);
        }
    }
    tg_hub_close(hfd);
    return NULL;
}

/* Thread 2: accept frames from hook.c over Unix socket and forward FRAM records to TCP client */
static void *ipc_thread(void *arg) {
    int srv = *(int *)arg;
    uint8_t *buf = (uint8_t *)malloc(STEREO_FRAM_HEAD + STEREO_MAX_FRAME_BYTES);
    if (!buf) return NULL;

    while (!g_stop) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (;;) {
            stereo_ipc_hdr_t ih;
            if (recv_all(c, &ih, sizeof ih) < 0) break;
            if (ih.data_len > STEREO_MAX_FRAME_BYTES) break;
            if (recv_all(c, buf + STEREO_FRAM_HEAD, ih.data_len) < 0) break;
            put_be64(buf + 0,  ih.t_us);
            put_be64(buf + 8,  ih.fb_ts);
            put_be32(buf + 16, ih.eye);
            put_be32(buf + 20, ih.w);
            put_be32(buf + 24, ih.h);
            put_be32(buf + 28, ih.fmt);
            (void)send_record("FRAM", buf, STEREO_FRAM_HEAD + ih.data_len);
        }
        close(c);
    }
    free(buf);
    return NULL;
}

int main(void) {
    struct sigaction sa_sig;
    memset(&sa_sig, 0, sizeof sa_sig);
    sa_sig.sa_handler = on_sig; /* No SA_RESTART so accept()/recv() unblock on SIGTERM */
    sigaction(SIGINT, &sa_sig, NULL);
    sigaction(SIGTERM, &sa_sig, NULL);
    signal(SIGPIPE, SIG_IGN);
    inject_set_cancel(&g_stop);

    const char *run = getenv("TG_RUN_DIR");
    if (!run || !*run) {
        fprintf(stderr, "stereo_cam: start via tinkerglass (TG_RUN_DIR unset)\n");
        return 2;
    }
    snprintf(g_run_dir, sizeof g_run_dir, "%s", run);
    snprintf(g_ipc_path, sizeof g_ipc_path, "%s/frames.sock", g_run_dir);
    snprintf(g_ctrl_path, sizeof g_ctrl_path, "%s/ctrl.shm", g_run_dir);

    /* Create shared-memory control block so connect/disconnect needs zero ptrace */
    int cfd = open(g_ctrl_path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (cfd < 0 || ftruncate(cfd, sizeof(stereo_ctrl_t)) < 0) {
        fprintf(stderr, "stereo_cam: ctrl.shm failed: %s\n", strerror(errno));
        return 1;
    }
    fchmod(cfd, 0666);
    void *cp = mmap(NULL, sizeof(stereo_ctrl_t), PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0);
    close(cfd);
    if (cp == MAP_FAILED) return 1;
    g_ctrl = (stereo_ctrl_t *)cp;
    memset(g_ctrl, 0, sizeof(stereo_ctrl_t));

    /* <mod_dir>/bin/stereo_cam -> <mod_dir>/stereo_cam.so (works in RAM dev push and installs) */
    char exe[256];
    ssize_t exelen = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (exelen <= 0) {
        fprintf(stderr, "stereo_cam: readlink(/proc/self/exe) failed\n");
        return 2;
    }
    exe[exelen] = '\0';
    for (int i = 0; i < 2; i++) {
        char *sl = strrchr(exe, '/');
        if (!sl) return 2;
        *sl = '\0';
    }
    snprintf(g_hook_so, sizeof g_hook_so, "%s/stereo_cam.so", exe);

    uint16_t port = STEREO_DEFAULT_PORT;

    unlink(g_ipc_path);
    int ipc_srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    struct sockaddr_un usa;
    memset(&usa, 0, sizeof usa);
    usa.sun_family = AF_UNIX;
    snprintf(usa.sun_path, sizeof usa.sun_path, "%s", g_ipc_path);
    if (ipc_srv < 0 || bind(ipc_srv, (struct sockaddr *)&usa, sizeof usa) < 0 || listen(ipc_srv, 2) < 0) {
        fprintf(stderr, "stereo_cam: unix bind %s failed: %s\n", g_ipc_path, strerror(errno));
        return 1;
    }

    int tcp_srv = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(tcp_srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = INADDR_ANY;
    if (tcp_srv < 0 || bind(tcp_srv, (struct sockaddr *)&sa, sizeof sa) < 0 || listen(tcp_srv, 2) < 0) {
        fprintf(stderr, "stereo_cam: tcp bind :%u failed: %s\n", port, strerror(errno));
        return 1;
    }

    pthread_t th_imu, th_ipc;
    pthread_create(&th_imu, NULL, imu_thread, NULL);
    pthread_create(&th_ipc, NULL, ipc_thread, &ipc_srv);

    /* Arm dji_media_server ONCE at startup so captures never stall DisplaySink */
    (void)ensure_media_server_armed();
    write_status("blue", "Waiting", "TCP :47900 — open 3D Real View (PiP off)");

    while (!g_stop) {
        int c = accept(tcp_srv, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            break;
        }
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        int sndbuf = 1024 * 1024;
        setsockopt(c, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof sndbuf);

        uint8_t hdr[8], body[STEREO_HELO_BODY];
        if (recv_all(c, hdr, 8) == 0 && get_be32(hdr) == 4u + STEREO_HELO_BODY &&
            memcmp(hdr + 4, "HELO", 4) == 0 && recv_all(c, body, STEREO_HELO_BODY) == 0) {
            uint32_t ver   = get_be32(body + 0);
            uint32_t scale = get_be32(body + 4);
            uint32_t fps   = get_be32(body + 8);
            uint32_t flags = get_be32(body + 12);
            if (ver == STEREO_WIRE_VERSION) {
                if (scale != 1 && scale != 2) scale = 2;
                if (fps < 1 || fps > 30) fps = 10;

                pthread_mutex_lock(&g_tx_mu);
                g_client_fd = c;
                pthread_mutex_unlock(&g_tx_mu);

                uint8_t info[STEREO_INFO_BODY];
                put_be32(info + 0, STEREO_WIRE_VERSION);
                put_be32(info + 4, scale);
                put_be32(info + 8, fps);
                put_be32(info + 12, flags);
                (void)send_record("INFO", info, sizeof info);

                (void)ensure_media_server_armed();
                set_capture(1, scale, fps, flags & STEREO_FLAG_LUMA_ONLY);
                write_status("green", "Streaming", scale == 1 ? "1280x720 stereo + 100Hz IMU" : "640x360 stereo + 100Hz IMU");

                /* Receive MSH3 3D world mesh updates or QUIT until client disconnects */
                uint8_t qh[8];
                size_t msh_cap = STEREO_MSH3_HEAD + STEREO_MAX_EDGES * sizeof(stereo_edge3d_t);
                uint8_t *msh_buf = (uint8_t *)malloc(msh_cap);
                while (!g_stop && msh_buf && recv_all(c, qh, 8) == 0) {
                    uint32_t rlen = get_be32(qh);
                    uint32_t blen = (rlen >= 4u) ? (rlen - 4u) : 0u;
                    if (memcmp(qh + 4, "QUIT", 4) == 0) break;
                    if (memcmp(qh + 4, "CAM2", 4) == 0 && blen == STEREO_CAM2_BODY) {
                        if (recv_all(c, msh_buf, blen) < 0) break;
                        if (g_ctrl) {
                            float f32[32];
                            memcpy(f32, msh_buf, sizeof f32);
                            for (int ei = 0; ei < 2; ei++) {
                                const float *p = &f32[ei * 16];
                                g_ctrl->cam2[ei].fx = p[0];
                                g_ctrl->cam2[ei].fy = p[1];
                                g_ctrl->cam2[ei].cx = p[2];
                                g_ctrl->cam2[ei].cy = p[3];
                                memcpy(g_ctrl->cam2[ei].R, p + 4, 9 * sizeof(float));
                                memcpy(g_ctrl->cam2[ei].t, p + 13, 3 * sizeof(float));
                            }
                            __atomic_store_n(&g_ctrl->cam2_valid, 1u, __ATOMIC_RELEASE);
                        }
                    } else if (memcmp(qh + 4, "MSH3", 4) == 0 && blen >= STEREO_MSH3_HEAD && blen <= msh_cap) {
                        if (recv_all(c, msh_buf, blen) < 0) break;
                        uint16_t ne = (uint16_t)((msh_buf[0] << 8) | msh_buf[1]);
                        uint8_t pct = msh_buf[2];
                        uint32_t expect = STEREO_MSH3_HEAD + (uint32_t)ne * (uint32_t)sizeof(stereo_edge3d_t);
                        if (ne <= STEREO_MAX_EDGES && blen == expect && g_ctrl) {
                            gui_hide_begin();
                            uint32_t back = 1u - (__atomic_load_n(&g_ctrl->hud_front, __ATOMIC_RELAXED) & 1u);
                            g_ctrl->hud_slot[back].n_edges = ne;
                            g_ctrl->hud_slot[back].hud_pct = pct;
                            memcpy(g_ctrl->hud_slot[back].hud_text, msh_buf + 4, 60);
                            g_ctrl->hud_slot[back].hud_text[59] = '\0';
                            const uint8_t *fp = msh_buf + 64;
                            float params[17];
                            memcpy(params, fp, sizeof params);
                            g_ctrl->hud_slot[back].fx = params[0];
                            g_ctrl->hud_slot[back].fy = params[1];
                            g_ctrl->hud_slot[back].cx = params[2];
                            g_ctrl->hud_slot[back].cy = params[3];
                            g_ctrl->hud_slot[back].baseline_m = params[4];
                            memcpy(g_ctrl->hud_slot[back].t_wc, &params[5], 3 * sizeof(float));
                            memcpy(g_ctrl->hud_slot[back].R_imu_ref, &params[8], 9 * sizeof(float));
                            if (ne) memcpy(g_ctrl->hud_slot[back].edges, msh_buf + STEREO_MSH3_HEAD, ne * sizeof(stereo_edge3d_t));
                            __atomic_store_n(&g_ctrl->hud_front, back, __ATOMIC_RELEASE);
                            __atomic_store_n(&g_ctrl->hud_active, 1u, __ATOMIC_RELEASE);
                        }
                    } else if (blen > 0) {
                        uint8_t skip[256];
                        while (blen > 0) {
                            uint32_t chunk = blen > sizeof skip ? (uint32_t)sizeof skip : blen;
                            if (recv_all(c, skip, chunk) < 0) { blen = 1; break; }
                            blen -= chunk;
                        }
                        if (blen > 0) break;
                    }
                }
                free(msh_buf);

                if (g_ctrl) {
                    __atomic_store_n(&g_ctrl->hud_active, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(&g_ctrl->cam2_valid, 0u, __ATOMIC_RELEASE);
                }
                gui_hide_end();
                set_capture(0, scale, fps, 0);
                pthread_mutex_lock(&g_tx_mu);
                g_client_fd = -1;
                pthread_mutex_unlock(&g_tx_mu);
                write_status("blue", "Waiting", "TCP :47900 — open 3D Real View (PiP off)");
            }
        }
        close(c);
    }

    if (g_ctrl) __atomic_store_n(&g_ctrl->hud_active, 0u, __ATOMIC_RELEASE);
    gui_hide_end();
    set_capture(0, 2, 10, 0);
    shutdown(tcp_srv, SHUT_RDWR);
    shutdown(ipc_srv, SHUT_RDWR);
    close(tcp_srv);
    close(ipc_srv);
    unlink(g_ipc_path);
    unlink(g_ctrl_path);
    pthread_join(th_imu, NULL);
    pthread_join(th_ipc, NULL);
    return 0;
}
