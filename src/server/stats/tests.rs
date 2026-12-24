//! The stats hub's pieces without a GPU: link gauges from fake NVML samples (a PCIe card, an
//! AC922's V100 with NVLink to the CPU and to peers, a GB10 on C2C), request rows, snapshots.

use std::time::{Duration, Instant};

use super::*;
use crate::dashboard::scale::LinkClass;
use crate::dashboard::snapshot::VramParts;
use crate::hw::counters::GpuInfo;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6 * b.abs().max(1.0)
}

/// An RTX 4090 as NVML reports it: PCIe 4.0 x16, 384-bit GDDR6X at 10501 MHz.
fn pcie_card(counted: bool) -> GpuLive {
    let mut g = GpuLive {
        index: 0,
        held: true,
        info: GpuInfo {
            name: "NVIDIA GeForce RTX 4090".into(),
            pcie_max_gen: Some(4),
            pcie_max_width: Some(16),
            mem_bus_bits: Some(384),
            max_mem_mhz: Some(10501),
            ..GpuInfo::default()
        },
        pcie_counted: counted,
        ..GpuLive::default()
    };
    g.totals.pcie_tx_bytes = 1.5e9;
    g.totals.pcie_rx_bytes = 3.0e9;
    g
}

/// An AC922 V100: three NVLink 2 links to the POWER9, three to the other GPU.
fn ac922_v100(index: u32) -> GpuLive {
    GpuLive {
        index,
        held: true,
        info: GpuInfo {
            name: "Tesla V100-SXM2-16GB".into(),
            pcie_max_gen: Some(3),
            pcie_max_width: Some(16),
            nvlinks: vec![
                LinkClass::Cpu,
                LinkClass::Cpu,
                LinkClass::Cpu,
                LinkClass::Peer,
                LinkClass::Peer,
                LinkClass::Peer,
            ],
            nvlink_version: Some(2),
            mem_bus_bits: Some(4096),
            max_mem_mhz: Some(877),
            ..GpuInfo::default()
        },
        nvlink_cpu: (4e9, 9e9),
        nvlink_peer: (1e9, 2e9),
        ..GpuLive::default()
    }
}

/// A DGX Spark's GB10: unified memory on C2C; NVML reports no C2C links or memory clock.
fn gb10(c2c: Option<(f64, f64)>) -> GpuLive {
    GpuLive {
        index: 0,
        held: true,
        info: GpuInfo {
            name: "NVIDIA GB10".into(),
            unified: true,
            gpm: true,
            ..GpuInfo::default()
        },
        c2c,
        gpm_dram_pct: Some(40.0),
        ..GpuLive::default()
    }
}

fn share(link: u64, device: u64) -> PhaseBytes {
    PhaseBytes {
        link,
        device,
        seconds: 2.0,
        steps: 10,
        ..PhaseBytes::default()
    }
}

#[test]
fn a_pcie_card_gets_one_pcie_gauge_at_gen_times_width() {
    let links = links_of(&pcie_card(true), &share(7e9 as u64, 0));
    assert_eq!(links.len(), 1);
    let l = &links[0];
    assert_eq!(l.kind, LinkKind::Pcie);
    assert_eq!(l.detail, "PCIe 4.0 x16");
    assert!(close(l.full_scale_gb_s.unwrap(), 1.969 * 16.0));
    assert_eq!(l.tx_bytes, Some(1.5e9));
    assert_eq!(l.rx_bytes, Some(3.0e9));
    assert_eq!(l.legion_rx_bytes, 7e9);
}

#[test]
fn pcie_without_nvml_throughput_has_no_needles_but_keeps_legion_bytes() {
    let links = links_of(&pcie_card(false), &share(5, 0));
    assert_eq!(links[0].tx_bytes, None);
    assert_eq!(links[0].rx_bytes, None);
    assert_eq!(links[0].legion_rx_bytes, 5.0);
    assert!(links[0].full_scale_gb_s.is_some());
}

#[test]
fn an_unknown_pcie_generation_has_no_full_scale() {
    let mut g = pcie_card(true);
    g.info.pcie_max_gen = None;
    let links = links_of(&g, &share(0, 0));
    assert_eq!(links[0].full_scale_gb_s, None);
    assert_eq!(links[0].detail, "");
}

#[test]
fn an_ac922_gpu_splits_nvlink_into_cpu_and_peer() {
    let links = links_of(&ac922_v100(0), &share(11, 0));
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].kind, LinkKind::NvlinkCpu);
    assert_eq!(links[0].detail, "3 links NVLink 2");
    assert_eq!(links[0].full_scale_gb_s, Some(75.0));
    assert_eq!(links[0].tx_bytes, Some(4e9));
    assert_eq!(links[0].rx_bytes, Some(9e9));
    assert_eq!(links[0].legion_rx_bytes, 11.0);
    assert_eq!(links[1].kind, LinkKind::NvlinkPeer);
    assert_eq!(links[1].full_scale_gb_s, Some(75.0));
    assert_eq!(links[1].tx_bytes, Some(1e9));
    // Peer copies are not model bytes.
    assert_eq!(links[1].legion_rx_bytes, 0.0);
}

#[test]
fn a_gb10_gets_a_c2c_gauge_measured_only_with_gpm_bytes() {
    let without = links_of(&gb10(None), &share(3, 0));
    assert_eq!(without.len(), 1);
    assert_eq!(without[0].kind, LinkKind::C2c);
    assert_eq!(without[0].tx_bytes, None);
    assert_eq!(without[0].legion_rx_bytes, 3.0);
    let with = links_of(&gb10(Some((2e9, 6e9))), &share(3, 0));
    assert_eq!(with[0].tx_bytes, Some(2e9));
    assert_eq!(with[0].rx_bytes, Some(6e9));
}

#[test]
fn c2c_full_scale_comes_from_nvml_links_when_reported() {
    let mut g = gb10(None);
    g.info.c2c_links = Some(4);
    g.info.c2c_max_mb_s = Some(100_000);
    let links = links_of(&g, &share(0, 0));
    assert_eq!(links[0].full_scale_gb_s, Some(400.0));
    assert_eq!(links[0].detail, "4 links");
}

#[test]
fn gpu_snaps_take_the_engines_gpus_and_share_its_bytes() {
    let live = [ac922_v100(0), ac922_v100(1), ac922_v100(2)];
    let header = Header {
        gpus: 2,
        vram_parts: vec![
            VramParts {
                weights: 4 << 30,
                kv: 3 << 30,
                states: 1 << 30,
                experts: 2 << 30,
                compute: 1 << 30,
            },
            VramParts {
                weights: 5 << 30,
                kv: 3 << 30,
                states: 1 << 30,
                experts: 2 << 30,
                compute: 1 << 30,
            },
        ],
        ..Header::default()
    };
    let mut stats = EngineStats::default();
    stats.model_bytes.prefill.kv_host = 8_000_000_000;
    stats.model_bytes.prefill.seconds = 2.0;
    let snaps = gpu_snaps(&live, &stats, &header);
    // Every card rides along; the one past the engine's count dims as idle.
    assert_eq!(snaps.len(), 3);
    assert_eq!(snaps[1].index, 1);
    // The held cards carry the layout's own parts; an idle one holds nothing of ours.
    assert_eq!(snaps[0].vram_parts.map(|p| p.total()), Some(11 << 30));
    assert_eq!(snaps[1].vram_parts.map(|p| p.weights), Some(5 << 30));
    assert_eq!(snaps[2].vram_parts, None);
    // The held cards share the engine's host bytes; each of the two takes half.
    assert!(snaps[0].links.iter().any(|l| l.legion_rx_bytes == 4e9));
    assert!(snaps[2].idle);
    assert!(snaps[2].links.iter().all(|l| l.legion_rx_bytes == 0.0));
    assert_eq!(snaps[2].memory.legion_bytes, 0);
    assert!(close(
        snaps[0].memory.peak_gb_s.unwrap(),
        4096.0 / 8.0 * 877.0 * 2.0 / 1e3
    ));
    assert_eq!(snaps[0].links.len(), 2);
    // No GPU count: every GPU NVML sees.
    let all = gpu_snaps(&live, &stats, &Header::default());
    assert_eq!(all.len(), 3);
    assert!(all.iter().all(|g| !g.idle));
}

#[test]
fn a_gb10_memory_gauge_uses_the_spec_peak_and_gpm() {
    let snaps = gpu_snaps(&[gb10(None)], &EngineStats::default(), &Header::default());
    let m = &snaps[0].memory;
    assert_eq!(m.peak_gb_s, Some(273.0));
    assert_eq!(m.gpm_dram_pct, Some(40.0));
    assert!(snaps[0].unified);
}

#[test]
fn a_gpu_carries_the_samplers_clock() {
    let mut g = ac922_v100(0);
    g.totals.seconds = 12.3;
    let snaps = gpu_snaps(&[g], &EngineStats::default(), &Header::default());
    assert_eq!(snaps[0].sampled_s, Some(12.3));
}

#[test]
fn a_unified_parts_nvml_memory_utilization_is_not_reported() {
    let mut g = gb10(None);
    g.mem_util_pct = Some(0.0);
    let snaps = gpu_snaps(&[g], &EngineStats::default(), &Header::default());
    assert_eq!(snaps[0].mem_busy_pct, None);
    let mut v = ac922_v100(0);
    v.mem_util_pct = Some(44.0);
    let snaps = gpu_snaps(&[v], &EngineStats::default(), &Header::default());
    assert_eq!(snaps[0].mem_busy_pct, Some(44.0));
}

#[test]
fn the_share_is_per_stage_with_one_stage_per_gpu_else_even() {
    let mut e = EngineSnap {
        prefill: share(10, 100),
        decode: share(10, 100),
        ..EngineSnap::default()
    };
    let even = legion_share(&e, 1, 2);
    assert_eq!(even.link, 10);
    assert_eq!(even.device, 100);
    e.stages = vec![share(1, 2), share(3, 4)];
    let staged = legion_share(&e, 1, 2);
    assert_eq!(staged.link, 3);
    assert_eq!(staged.device, 4);
}

#[test]
fn endpoints_by_route() {
    assert_eq!(endpoint_of("/v1/chat/completions"), "chat");
    assert_eq!(endpoint_of("/v1/completions"), "completions");
    assert_eq!(endpoint_of("/v1/messages"), "messages");
    assert_eq!(endpoint_of("/v1/responses"), "responses");
    assert_eq!(endpoint_of("/v1/models"), "other");
}

#[test]
fn a_request_goes_queued_prefill_decode_and_leaves() {
    let hub = StatsHub::new(None);
    let r = hub.begin();
    let now = Instant::now();
    let row = |hub: &StatsHub, at: Instant| {
        hub.snapshot(&EngineStats::default(), &[], Err("test".into()), at)
            .requests
    };
    let rows = row(&hub, now);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].state, "queued");
    assert_eq!(rows[0].endpoint, "other");
    assert_eq!(rows[0].prompt_tokens, None);
    r.started(1234);
    assert_eq!(row(&hub, now)[0].state, "prefill");
    assert_eq!(row(&hub, now)[0].prompt_tokens, Some(1234));
    let first = r.start + Duration::from_millis(250);
    r.output(first);
    for i in 1..=10 {
        r.output(first + Duration::from_millis(10 * i));
    }
    let later = first + Duration::from_secs(1);
    let rows = row(&hub, later);
    assert_eq!(rows[0].state, "decode");
    assert_eq!(rows[0].generated, 11);
    assert_eq!(rows[0].ttft_ms, Some(250));
    // Ten tokens after the first, over the second since it.
    assert!(close(rows[0].tok_s.unwrap(), 10.0));
    hub.end(&r);
    assert!(row(&hub, later).is_empty());
}

#[tokio::test]
async fn requests_take_their_endpoint_from_the_middleware() {
    let hub = StatsHub::new(None);
    let r = ENDPOINT.scope("chat", async { hub.begin() }).await;
    assert_eq!(r.endpoint, "chat");
}

#[test]
fn a_snapshot_without_a_sampler_says_why() {
    let hub = StatsHub::new(None);
    hub.set_header(Header {
        model: "m".into(),
        ..Header::default()
    });
    let s = hub.snapshot(
        &EngineStats {
            prompt_tokens: 5,
            ..EngineStats::default()
        },
        &[],
        Err("NVML: not found".into()),
        Instant::now(),
    );
    assert_eq!(s.version, VERSION);
    assert_eq!(s.header.model, "m");
    assert_eq!(s.engine.prompt_tokens, 5);
    assert!(!s.hw.sampling);
    assert_eq!(s.hw.reason.as_deref(), Some("NVML: not found"));
    assert!(s.gpus.is_empty());
    // No slots view from the engine: none in the snapshot, and no warm count.
    assert!(s.slots.is_empty());
    assert_eq!(s.engine.warm, None);
}

#[test]
fn latencies_land_in_the_snapshot() {
    let hub = StatsHub::new(None);
    let now = Instant::now();
    for _ in 0..10 {
        hub.ttft.record(now, 0.2);
        hub.itl.record(now, 0.02);
    }
    let s = hub.snapshot(&EngineStats::default(), &[], Err(String::new()), now);
    assert_eq!(s.latency.ttft_samples, 10);
    assert_eq!(s.latency.itl_samples, 10);
    let p50 = s.latency.ttft_p50_ms.unwrap();
    assert!((200.0..=240.0).contains(&p50), "{p50}");
}

#[test]
fn slots_number_admitted_requests_and_keep_the_last_prompt() {
    let hub = StatsHub::new(None);
    // Idle: padded up to max-seqs.
    assert_eq!(hub.slots(2), vec![Slot::default(); 2]);
    let a = hub.begin();
    let b = hub.begin();
    // Queued requests hold no slot.
    assert_eq!(hub.slots(0), Vec::<Slot>::new());
    hub.admit(&a, 100);
    hub.admit(&b, 7);
    let s = hub.slots(4);
    assert_eq!(s.len(), 4);
    assert_eq!((s[0].request, s[0].n_prompt_tokens), (Some(a.id), 100));
    assert_eq!((s[1].request, s[1].n_prompt_tokens), (Some(b.id), 7));
    assert_eq!(s[2], Slot::default());
    // A finished request frees its slot and leaves its prompt size; the next takes it.
    hub.end(&a);
    assert_eq!(
        hub.slots(0)[0],
        Slot {
            request: None,
            n_prompt_tokens: 100
        }
    );
    let c = hub.begin();
    hub.admit(&c, 3);
    assert_eq!(hub.slots(0)[0].request, Some(c.id));
    // Ending twice, or a request never admitted, frees nothing else.
    hub.end(&a);
    let d = hub.begin();
    hub.end(&d);
    assert_eq!(hub.slots(0)[0].request, Some(c.id));
    assert_eq!(hub.slots(0)[1].request, Some(b.id));
}

#[test]
fn slots_join_their_request_rows_and_count_warm() {
    use crate::engine::slot_board::{SlotState, SlotView};
    let hub = StatsHub::new(None);
    let r = hub.begin();
    r.started(5840);
    let first = r.start + Duration::from_millis(210);
    r.output(first);
    r.output(first + Duration::from_millis(500));
    let now = first + Duration::from_secs(1);
    let decode = SlotView {
        state: SlotState::Decode,
        request: Some(r.id()),
        context: 6052,
        prompt: 5840,
        generated: 212,
        kv_slot: Some(0),
        ..SlotView::default()
    };
    let warm = SlotView {
        state: SlotState::Warm,
        request: Some(9),
        context: 2300,
        prompt: 2000,
        generated: 300,
        idle_ms: Some(62_000),
        ..SlotView::default()
    };
    // Two replicas: the second's slot 0 is warm.
    let groups = vec![
        vec![decode, SlotView::default()],
        vec![warm, SlotView::default()],
    ];
    let s = hub.snapshot(&EngineStats::default(), &groups, Err(String::new()), now);
    assert_eq!(s.slots.len(), 4);
    assert_eq!(s.engine.warm, Some(1));
    let d = &s.slots[0];
    assert_eq!((d.group, d.slot, d.state.as_str()), (0, 0, "decode"));
    assert_eq!(d.request, Some(r.id()));
    assert_eq!(d.context_tokens, 6052);
    assert_eq!((d.prompt_tokens, d.generated), (Some(5840), Some(212)));
    assert_eq!(d.ttft_ms, Some(210));
    assert_eq!(d.age_ms, Some(1210));
    assert!(d.tok_s.is_some());
    assert_eq!(d.kv_slot, Some(0));
    let f = &s.slots[1];
    assert_eq!((f.group, f.slot, f.state.as_str()), (0, 1, "free"));
    assert_eq!((f.request, f.prompt_tokens, f.age_ms), (None, None, None));
    let w = &s.slots[2];
    assert_eq!((w.group, w.slot, w.state.as_str()), (1, 0, "warm"));
    // A warm slot: no rate or TTFT; its age is the time since it finished.
    assert_eq!((w.tok_s, w.ttft_ms, w.age_ms), (None, None, Some(62_000)));
    assert_eq!(w.request, Some(9));
}

#[test]
fn snapshots_without_slots_still_parse_and_new_ones_name_them() {
    // A snapshot from a server before the slots view: no `slots`, no `warm`.
    let mut v = serde_json::to_value(Snapshot::default()).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("slots");
    o["engine"].as_object_mut().unwrap().remove("warm");
    let old: Snapshot = serde_json::from_value(v).unwrap();
    assert!(old.slots.is_empty());
    assert_eq!(old.engine.warm, None);
    let new = serde_json::to_value(Snapshot {
        slots: vec![crate::dashboard::snapshot::SlotSnap {
            state: "free".into(),
            ..Default::default()
        }],
        ..Snapshot::default()
    })
    .unwrap();
    let slot = &new["slots"][0];
    for key in [
        "group",
        "slot",
        "state",
        "request",
        "context_tokens",
        "prompt_tokens",
        "generated",
        "tok_s",
        "ttft_ms",
        "age_ms",
        "ring",
        "kv_slot",
    ] {
        assert!(slot.get(key).is_some(), "{key}");
    }
    assert!(new["engine"].get("warm").is_some());
}

#[test]
fn the_request_number_reaches_the_engine_thread_local() {
    use crate::dashboard::hub::{current_request, with_request};
    assert_eq!(current_request(), 0);
    assert_eq!(with_request(42, current_request), 42);
    assert_eq!(current_request(), 0);
}

#[test]
fn ram_joins_the_ledger_onto_each_numa_node() {
    let gib = 1u64 << 30;
    let ledger = vec![
        HostLedger {
            node: Some(8),
            parts: RamParts {
                experts: 30 * gib,
                ..Default::default()
            },
        },
        HostLedger {
            node: Some(0),
            parts: RamParts {
                experts: 36 * gib,
                kv: 21 * gib,
                ..Default::default()
            },
        },
        HostLedger {
            node: None,
            parts: RamParts {
                weights: 4 * gib,
                ..Default::default()
            },
        },
    ];
    let nodes = vec![
        crate::hw::host_mem::NodeMem {
            node: Some(0),
            total: 266 * gib,
            free: 61 * gib,
            cache: 27 * gib,
        },
        crate::hw::host_mem::NodeMem {
            node: Some(8),
            total: 266 * gib,
            free: 58 * gib,
            cache: 29 * gib,
        },
    ];
    let rows = ram_snap(&ledger, &nodes);
    assert_eq!(
        rows.iter().map(|r| r.node).collect::<Vec<_>>(),
        vec![Some(0), Some(8), None]
    );
    assert_eq!(rows[0].legion.experts, 36 * gib);
    assert_eq!(rows[0].legion.kv, 21 * gib);
    assert_eq!(rows[1].legion.experts, 30 * gib);
    // The unbound row carries only what no node's totals cover.
    assert_eq!(rows[2].node, None);
    assert_eq!(rows[2].legion.weights, 4 * gib);
    assert_eq!(rows[2].total, 4 * gib);
    assert_eq!(rows[2].free, 0);
}

#[test]
fn ram_folds_the_ledger_into_a_single_node_host() {
    let gib = 1u64 << 30;
    let ledger = vec![HostLedger {
        node: None,
        parts: RamParts {
            experts: 66 * gib,
            ..Default::default()
        },
    }];
    let nodes = vec![crate::hw::host_mem::NodeMem {
        node: None,
        total: 533 * gib,
        free: 120 * gib,
        cache: 0,
    }];
    let rows = ram_snap(&ledger, &nodes);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].node, None);
    assert_eq!(rows[0].total, 533 * gib);
    assert_eq!(rows[0].legion.experts, 66 * gib);
}

#[test]
fn ram_without_a_host_reader_falls_back_to_the_ledger() {
    let gib = 1u64 << 30;
    let ledger = vec![
        HostLedger {
            node: Some(0),
            parts: RamParts {
                kv: 21 * gib,
                ..Default::default()
            },
        },
        // A second use of the same node joins its row rather than splitting it in two.
        HostLedger {
            node: Some(0),
            parts: RamParts {
                weights: 4 * gib,
                ..Default::default()
            },
        },
        HostLedger {
            node: Some(8),
            parts: RamParts {
                experts: 30 * gib,
                ..Default::default()
            },
        },
    ];
    let rows = ram_snap(&ledger, &[]);
    assert_eq!(
        rows.iter().map(|r| r.node).collect::<Vec<_>>(),
        vec![Some(0), Some(8)]
    );
    assert_eq!(rows[0].node, Some(0));
    // Without sysfs the row's totals are Legion's own share: the bar reads as all one part.
    assert_eq!(rows[0].total, 25 * gib);
    assert_eq!(rows[0].legion.kv, 21 * gib);
    assert_eq!(rows[0].legion.weights, 4 * gib);
    assert_eq!(rows[0].free, 0);
    assert_eq!(rows[1].legion.experts, 30 * gib);
}
