"""Synthetic network flow telemetry with realistic attack traffic.

Flows carry the fields a NetFlow/Zeek pipeline actually produces, and each
attack class has a distinct statistical signature rather than a random label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATTACKS = {
    "benign": ("-", "-"),
    "port_scan": ("T1046", "Discovery / Network Service Discovery"),
    "brute_force": ("T1110", "Credential Access / Brute Force"),
    "ddos": ("T1498", "Impact / Network Denial of Service"),
    "data_exfiltration": ("T1048", "Exfiltration Over Alternative Protocol"),
    "c2_beacon": ("T1071.001", "Command and Control / Web Protocols"),
    "lateral_movement": ("T1021", "Lateral Movement / Remote Services"),
}

COMMON_PORTS = [80, 443, 22, 53, 3389, 445, 8080, 25, 3306, 5432]


def _flow(rng, **kw):
    base = dict(duration=0.0, src_bytes=0.0, dst_bytes=0.0, src_pkts=0.0,
                dst_pkts=0.0, dst_port=443, protocol=6, syn_count=1.0,
                ack_count=1.0, rst_count=0.0, fin_count=1.0,
                distinct_dst_ports=1.0, distinct_dst_ips=1.0,
                failed_logins=0.0, tls_ja3_rare=0.0, label="benign")
    base.update(kw)
    return base


def generate(n_benign: int = 60000, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    # ---------------- benign: web, DNS, SSH admin, file shares ------------- #
    for _ in range(n_benign):
        kind = rng.choice(["web", "dns", "ssh", "smb", "db"],
                          p=[0.55, 0.18, 0.09, 0.11, 0.07])
        if kind == "web":
            dur = float(rng.lognormal(0.4, 1.0))
            sb = float(rng.lognormal(6.6, 1.1))
            db_ = float(rng.lognormal(8.9, 1.3))
            port = int(rng.choice([80, 443], p=[0.15, 0.85]))
        elif kind == "dns":
            dur = float(rng.lognormal(-2.6, 0.6))
            sb, db_ = float(rng.lognormal(4.0, .5)), float(rng.lognormal(4.9, .7))
            port = 53
        elif kind == "ssh":
            dur = float(rng.lognormal(4.2, 1.4))
            sb, db_ = float(rng.lognormal(8.4, 1.3)), float(rng.lognormal(8.8, 1.4))
            port = 22
        elif kind == "smb":
            dur = float(rng.lognormal(1.6, 1.2))
            sb, db_ = float(rng.lognormal(8.0, 1.5)), float(rng.lognormal(9.4, 1.6))
            port = 445
        else:
            dur = float(rng.lognormal(0.9, 1.1))
            sb, db_ = float(rng.lognormal(6.9, 1.0)), float(rng.lognormal(8.2, 1.2))
            port = int(rng.choice([3306, 5432]))
        pk_s = max(1.0, sb / rng.uniform(300, 1400))
        pk_d = max(1.0, db_ / rng.uniform(400, 1500))
        rows.append(_flow(rng, duration=dur, src_bytes=sb, dst_bytes=db_,
                          src_pkts=pk_s, dst_pkts=pk_d, dst_port=port,
                          syn_count=float(rng.integers(1, 3)),
                          ack_count=float(pk_s + pk_d),
                          fin_count=float(rng.integers(0, 3)),
                          distinct_dst_ports=float(rng.integers(1, 4)),
                          distinct_dst_ips=float(rng.integers(1, 5)),
                          failed_logins=float(rng.binomial(2, 0.04)),
                          tls_ja3_rare=float(rng.random() < 0.02)))

    # Real attackers hide. A fixed fraction of every attack class below is
    # "stealthy": its features are drawn to overlap benign traffic (low-and-slow
    # scans, jittered beacons, exfiltration paced to look like a backup). An
    # earlier version without this produced 100% accuracy -- a property of the
    # generator, not of the detector.
    STEALTH = 0.38

    def stealthy() -> bool:
        return rng.random() < STEALTH

    # ---------------- port scan: many ports, tiny flows, RSTs -------------- #
    for _ in range(1500):
        if stealthy():          # low-and-slow: few ports, paced, looks like admin
            rows.append(_flow(rng, duration=float(rng.lognormal(0.2, 1.1)),
                              src_bytes=float(rng.uniform(60, 900)),
                              dst_bytes=float(rng.uniform(40, 800)),
                              src_pkts=float(rng.integers(1, 9)),
                              dst_pkts=float(rng.integers(1, 8)),
                              dst_port=int(rng.choice(COMMON_PORTS)),
                              syn_count=float(rng.integers(1, 4)),
                              ack_count=float(rng.integers(1, 10)),
                              rst_count=float(rng.integers(0, 2)),
                              fin_count=float(rng.integers(0, 2)),
                              distinct_dst_ports=float(rng.integers(3, 18)),
                              distinct_dst_ips=float(rng.integers(1, 8)),
                              label="port_scan"))
            continue
        rows.append(_flow(rng, duration=float(rng.lognormal(-4.0, 0.7)),
                          src_bytes=float(rng.uniform(40, 130)),
                          dst_bytes=float(rng.uniform(0, 70)),
                          src_pkts=float(rng.integers(1, 3)),
                          dst_pkts=float(rng.integers(0, 2)),
                          dst_port=int(rng.integers(1, 65535)),
                          syn_count=float(rng.integers(1, 3)),
                          ack_count=float(rng.integers(0, 2)),
                          rst_count=float(rng.integers(1, 4)),
                          fin_count=0.0,
                          distinct_dst_ports=float(rng.integers(120, 2000)),
                          distinct_dst_ips=float(rng.integers(1, 6)),
                          label="port_scan"))

    # ---------------- brute force: repeated short auth attempts ------------ #
    for _ in range(1100):
        if stealthy():          # password spraying: few tries per account
            rows.append(_flow(rng, duration=float(rng.lognormal(1.2, 1.2)),
                              src_bytes=float(rng.lognormal(7.0, 1.2)),
                              dst_bytes=float(rng.lognormal(7.4, 1.3)),
                              src_pkts=float(rng.integers(5, 40)),
                              dst_pkts=float(rng.integers(5, 36)),
                              dst_port=int(rng.choice([22, 3389, 445])),
                              ack_count=float(rng.integers(10, 60)),
                              failed_logins=float(rng.integers(2, 6)),
                              distinct_dst_ips=float(rng.integers(1, 4)),
                              label="brute_force"))
            continue
        rows.append(_flow(rng, duration=float(rng.lognormal(-0.4, 0.6)),
                          src_bytes=float(rng.uniform(260, 1100)),
                          dst_bytes=float(rng.uniform(180, 900)),
                          src_pkts=float(rng.integers(6, 20)),
                          dst_pkts=float(rng.integers(5, 18)),
                          dst_port=int(rng.choice([22, 3389, 445, 21])),
                          syn_count=float(rng.integers(1, 3)),
                          ack_count=float(rng.integers(8, 26)),
                          rst_count=float(rng.integers(0, 2)),
                          failed_logins=float(rng.integers(8, 90)),
                          distinct_dst_ports=1.0,
                          distinct_dst_ips=float(rng.integers(1, 3)),
                          label="brute_force"))

    # ---------------- DDoS: huge packet rate, no response ------------------ #
    for _ in range(1300):
        if stealthy():          # application-layer DDoS: looks like real HTTP
            pk = float(rng.integers(40, 700))
            rows.append(_flow(rng, duration=float(rng.uniform(1.0, 30.0)),
                              src_bytes=pk * rng.uniform(180, 900),
                              dst_bytes=float(rng.lognormal(7.5, 1.4)),
                              src_pkts=pk, dst_pkts=pk * rng.uniform(0.4, 1.2),
                              dst_port=int(rng.choice([80, 443])),
                              syn_count=float(rng.integers(1, 6)),
                              ack_count=pk * rng.uniform(0.8, 1.5),
                              label="ddos"))
            continue
        pk = float(rng.integers(900, 22000))
        rows.append(_flow(rng, duration=float(rng.uniform(0.4, 9.0)),
                          src_bytes=pk * rng.uniform(44, 120),
                          dst_bytes=float(rng.uniform(0, 500)),
                          src_pkts=pk, dst_pkts=float(rng.integers(0, 12)),
                          dst_port=int(rng.choice([80, 443, 53])),
                          syn_count=pk * rng.uniform(0.75, 1.0),
                          ack_count=float(rng.integers(0, 25)),
                          rst_count=float(rng.integers(0, 60)),
                          distinct_dst_ips=1.0, label="ddos"))

    # ---------------- exfiltration: huge upload, long, odd port ------------ #
    for _ in range(800):
        if stealthy():          # paced to look like an ordinary SMB/web upload
            sb = float(rng.lognormal(10.5, 1.3))
            rows.append(_flow(rng, duration=float(rng.lognormal(3.0, 1.3)),
                              src_bytes=sb, dst_bytes=float(rng.lognormal(8.4, 1.3)),
                              src_pkts=sb / rng.uniform(600, 1400),
                              dst_pkts=float(rng.integers(20, 400)),
                              dst_port=int(rng.choice([443, 445, 80])),
                              ack_count=float(rng.integers(60, 1200)),
                              tls_ja3_rare=float(rng.random() < 0.12),
                              label="data_exfiltration"))
            continue
        sb = float(rng.lognormal(15.2, 0.9))
        rows.append(_flow(rng, duration=float(rng.lognormal(5.6, 1.0)),
                          src_bytes=sb, dst_bytes=float(rng.lognormal(6.0, 1.0)),
                          src_pkts=sb / rng.uniform(900, 1500),
                          dst_pkts=float(rng.integers(20, 300)),
                          dst_port=int(rng.choice([443, 53, 8080, 22, 21])),
                          ack_count=float(rng.integers(500, 9000)),
                          fin_count=float(rng.integers(0, 3)),
                          tls_ja3_rare=float(rng.random() < 0.55),
                          label="data_exfiltration"))

    # ---------------- C2 beacon: small, regular, rare JA3 ------------------ #
    for _ in range(950):
        if stealthy():          # jittered beacon on a common JA3, like polling
            rows.append(_flow(rng, duration=float(rng.lognormal(-0.5, 1.0)),
                              src_bytes=float(rng.lognormal(6.4, 1.0)),
                              dst_bytes=float(rng.lognormal(7.2, 1.2)),
                              src_pkts=float(rng.integers(3, 25)),
                              dst_pkts=float(rng.integers(3, 30)),
                              dst_port=int(rng.choice([443, 80, 53])),
                              ack_count=float(rng.integers(5, 50)),
                              distinct_dst_ips=float(rng.integers(1, 3)),
                              tls_ja3_rare=float(rng.random() < 0.15),
                              label="c2_beacon"))
            continue
        rows.append(_flow(rng, duration=float(rng.lognormal(-0.9, 0.25)),
                          src_bytes=float(rng.normal(620, 70)),
                          dst_bytes=float(rng.normal(900, 110)),
                          src_pkts=float(rng.integers(4, 9)),
                          dst_pkts=float(rng.integers(4, 10)),
                          dst_port=int(rng.choice([443, 80, 8443])),
                          ack_count=float(rng.integers(6, 16)),
                          distinct_dst_ips=1.0,
                          tls_ja3_rare=float(rng.random() < 0.85),
                          label="c2_beacon"))

    # ---------------- lateral movement: internal admin protocols ----------- #
    for _ in range(700):
        if stealthy():          # indistinguishable from legitimate admin work
            rows.append(_flow(rng, duration=float(rng.lognormal(1.7, 1.3)),
                              src_bytes=float(rng.lognormal(8.4, 1.4)),
                              dst_bytes=float(rng.lognormal(9.2, 1.5)),
                              src_pkts=float(rng.integers(10, 300)),
                              dst_pkts=float(rng.integers(10, 280)),
                              dst_port=int(rng.choice([445, 3389])),
                              ack_count=float(rng.integers(20, 600)),
                              failed_logins=float(rng.binomial(2, 0.1)),
                              distinct_dst_ips=float(rng.integers(2, 9)),
                              distinct_dst_ports=float(rng.integers(1, 5)),
                              label="lateral_movement"))
            continue
        rows.append(_flow(rng, duration=float(rng.lognormal(2.4, 1.1)),
                          src_bytes=float(rng.lognormal(10.2, 1.0)),
                          dst_bytes=float(rng.lognormal(9.6, 1.1)),
                          src_pkts=float(rng.integers(60, 1200)),
                          dst_pkts=float(rng.integers(50, 1000)),
                          dst_port=int(rng.choice([445, 3389, 5985, 135])),
                          ack_count=float(rng.integers(100, 2200)),
                          failed_logins=float(rng.integers(0, 5)),
                          distinct_dst_ips=float(rng.integers(6, 60)),
                          distinct_dst_ports=float(rng.integers(2, 10)),
                          label="lateral_movement"))

    # benign traffic that legitimately looks hostile: nightly backups, vuln
    # scanners run by the security team, CDN bursts, monitoring pollers
    for _ in range(900):
        kind = rng.integers(0, 4)
        if kind == 0:        # backup upload -> resembles exfiltration
            sb = float(rng.lognormal(13.8, 1.0))
            rows.append(_flow(rng, duration=float(rng.lognormal(5.0, 1.0)),
                              src_bytes=sb, dst_bytes=float(rng.lognormal(6.5, 1.0)),
                              src_pkts=sb / rng.uniform(900, 1500),
                              dst_pkts=float(rng.integers(20, 250)),
                              dst_port=443, ack_count=float(rng.integers(400, 7000))))
        elif kind == 1:      # authorised vuln scan -> resembles a port scan
            rows.append(_flow(rng, duration=float(rng.lognormal(-3.4, 0.8)),
                              src_bytes=float(rng.uniform(50, 200)),
                              dst_bytes=float(rng.uniform(0, 160)),
                              src_pkts=float(rng.integers(1, 4)),
                              dst_pkts=float(rng.integers(0, 3)),
                              dst_port=int(rng.integers(1, 65535)),
                              rst_count=float(rng.integers(0, 3)),
                              distinct_dst_ports=float(rng.integers(80, 1200))))
        elif kind == 2:      # monitoring poller -> resembles a C2 beacon
            rows.append(_flow(rng, duration=float(rng.lognormal(-1.0, 0.3)),
                              src_bytes=float(rng.normal(700, 90)),
                              dst_bytes=float(rng.normal(1000, 150)),
                              src_pkts=float(rng.integers(4, 10)),
                              dst_pkts=float(rng.integers(4, 11)),
                              dst_port=443, ack_count=float(rng.integers(6, 18)),
                              distinct_dst_ips=1.0,
                              tls_ja3_rare=float(rng.random() < 0.3)))
        else:                # CDN burst -> resembles application-layer DDoS
            pk = float(rng.integers(300, 3000))
            rows.append(_flow(rng, duration=float(rng.uniform(0.5, 12.0)),
                              src_bytes=pk * rng.uniform(120, 700),
                              dst_bytes=float(rng.lognormal(8.0, 1.2)),
                              src_pkts=pk, dst_pkts=pk * rng.uniform(0.5, 1.3),
                              dst_port=80, ack_count=pk * rng.uniform(0.9, 1.4)))

    df = pd.DataFrame(rows)
    # 2% label noise -- ground truth from a real SOC is never perfect
    flip = rng.random(len(df)) < 0.02
    df.loc[flip, "label"] = rng.choice(list(ATTACKS), flip.sum())
    # derived ratios a NIDS analyst would actually compute
    df["bytes_ratio"] = df.src_bytes / df.dst_bytes.clip(lower=1)
    df["pkts_ratio"] = df.src_pkts / df.dst_pkts.clip(lower=1)
    df["bytes_per_pkt_src"] = df.src_bytes / df.src_pkts.clip(lower=1)
    df["pkt_rate"] = (df.src_pkts + df.dst_pkts) / df.duration.clip(lower=1e-3)
    df["syn_ack_ratio"] = df.syn_count / df.ack_count.clip(lower=1)
    df["is_common_port"] = df.dst_port.isin(COMMON_PORTS).astype(float)
    df["log_duration"] = np.log1p(df.duration)
    df["log_src_bytes"] = np.log1p(df.src_bytes)
    df["log_dst_bytes"] = np.log1p(df.dst_bytes)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
