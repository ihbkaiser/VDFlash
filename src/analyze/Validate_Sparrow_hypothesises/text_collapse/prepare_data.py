"""Prepare clean long-text and 400-token multimodal manifests for Option 1."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.run_multimodel_visual_text_cross_replay import (
    check_free_disk_gib,
)
from src.analyze.Validate_Sparrow_hypothesises.text_collapse.common import (
    DEFAULT_DATA_DIR,
    FREE_MT_MAX_PER_TURN,
    FREE_MT_MAX_TOTAL,
    LENGTH_GRID_MM,
    LENGTH_GRID_PURE,
    ngram_repetition_rate,
)

MIN_DOC_TOKENS = 26500
MAX_DOC_REP8 = 0.05
TARGET_POOL_SIZE = 25
TARGET_GOVREPORT = 13
TARGET_NARRATIVEQA = 12

STRUCTURED_2A_PURE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("2a_pure_01", "Write an exhaustive, non-repetitive technical monograph with 12 numbered sections covering the design, memory hierarchy, failure modes, and optimization of modern GPU speculative decoding systems for long-context language models. Include concrete mathematical derivations, pseudocode sketches, and trade-off analyses across hardware generations. Aim for over 3,000 words without repeating earlier paragraphs."),
    ("2a_pure_02", "Produce a comprehensive 12-section engineering manual on designing a fault-tolerant distributed storage engine from first principles: write-ahead logging, LSM compaction, Raft consensus, snapshot isolation, tail-latency mitigation, erasure coding, geo-replication, observability, chaos testing, capacity planning, security hardening, and migration strategies. Write richly and avoid repetition, targeting 3,000+ words."),
    ("2a_pure_03", "Draft a detailed 12-section textbook chapter explaining transformer attention mechanisms and positional encodings: scaled dot-product attention, multi-head and grouped-query attention, KV caching, FlashAttention tiling, sinusoidal embeddings, RoPE, ALiBi, YaRN/long-context scaling, multimodal 3D M-RoPE, softmax sinks, sparse attention, and linear/state-space hybrids. Provide clear explanations and formulas across 3,000+ words."),
    ("2a_pure_04", "Write a thorough 12-section historical and analytical survey of urban transit infrastructure across East Asia, Europe, and North America, examining governance models, signaling automation, fare integration, tunneling geology, station architecture, freight-passenger conflicts, climate resilience, land-value capture, accessibility engineering, maintenance economics, cybersecurity, and future automation. Target 3,000+ non-repetitive words."),
    ("2a_pure_05", "Compose a detailed 12-section compiler textbook exposition detailing how a modern ahead-of-time optimizing compiler transforms high-level source code into SIMD machine code: lexing, parsing, AST lowering, SSA construction, type inference, escape analysis, loop transformations, alias analysis, instruction selection, graph-coloring register allocation, link-time optimization, and profile-guided feedback. Aim for 3,000+ words."),
    ("2a_pure_06", "Create a comprehensive 12-section scientific monograph on ocean thermohaline circulation and its coupling to atmospheric weather systems: water-mass formation, salinity dynamics, Coriolis forcing, western boundary currents, upwelling zones, El Nino oscillations, deep-ocean carbon sequestration, paleoclimate proxies, satellite altimetry, autonomous Argo floats, coupled GCM parameterization, and projection uncertainty. Write 3,000+ detailed words."),
    ("2a_pure_07", "Write a rigorous 12-section systems guide to modern Linux kernel internals: boot sequence and firmware handoff, virtual memory and page reclamation, CFS/EEVDF scheduling, interrupt handling, VFS and page cache, eBPF verification, cgroups v2 isolation, TCP congestion control, io_uring asynchronous I/O, locking primitives, perf profiling, and kernel live-patching. Target 3,000+ non-repetitive words."),
    ("2a_pure_08", "Draft a thorough 12-section analytical report on grid-scale renewable energy integration: solar/wind variability statistics, inverter-based grid-forming control, pumped-hydro and battery storage chemistry, HVDC transmission design, synchronous inertia, demand response markets, hydrogen electrolysis economics, forecasting pipelines, extreme-weather hardening, substation protection, regulatory settlement, and decarbonization pathways. Target 3,000+ words."),
    ("2a_pure_09", "Compose a detailed 12-section reference guide to cryptographic protocol engineering: entropy sources, symmetric AEAD modes, key derivation, elliptic-curve arithmetic, TLS 1.3 handshake analysis, certificate transparency, zero-knowledge SNARK foundations, threshold signatures, oblivious RAM, post-quantum lattice schemes, side-channel resistance, and formal protocol verification. Provide thorough technical prose across 3,000+ words."),
    ("2a_pure_10", "Write a comprehensive 12-section monograph on precision agriculture and autonomous field robotics: soil microbiome sensing, multispectral drone imaging, RTK-GNSS localization, SLAM in unstructured orchards, hydraulic actuation, variable-rate irrigation, disease classification models, edge compute thermal design, battery swap logistics, cooperative swarm scheduling, regulatory safety envelopes, and lifecycle economics. Target 3,000+ words."),
    ("2a_pure_11", "Produce an in-depth 12-section guide to database query optimization: relational algebra rewrites, cardinality estimation histograms, HyperLogLog sketches, join ordering dynamic programming, hash vs sort-merge joins, columnar compression, late materialization, vectorized SIMD execution, materialized views, adaptive query feedback, distributed shuffling, and spill-to-disk scheduling. Target 3,000+ non-repetitive words."),
    ("2a_pure_12", "Draft a detailed 12-section medical engineering overview of modern diagnostic imaging modalities: X-ray physics and CT reconstruction, MRI relaxation times and k-space trajectories, ultrasound beamforming, PET coincidence detection, contrast agent pharmacokinetics, motion artifact correction, radiation dosimetry, DICOM interoperability, detector electronics, image registration, quality assurance phantoms, and clinical workflow integration. Write 3,000+ words."),
    ("2a_pure_13", "Write an exhaustive 12-section treatise on semiconductor lithography and CMOS fabrication: crystal pulling and wafer prep, cleanroom contamination control, thermal oxidation, DUV vs EUV optics, photoresist chemistry, reactive ion etching, atomic layer deposition, chemical-mechanical planarization, FinFET vs GAA nanosheets, copper/cobalt interconnects, backside power delivery, and yield metrology. Target 3,000+ words."),
    ("2a_pure_14", "Compose a thorough 12-section guide to high-frequency numerical weather prediction and storm modeling: primitive equations, hydrostatic vs non-hydrostatic cores, spectral vs finite-volume discretization, planetary boundary layers, microphysics parameterization, radiative transfer, ensemble Kalman filtering, satellite radiance assimilation, GPU porting challenges, verification skill scores, severe convection case studies, and hybrid ML downscaling. Write 3,000+ words."),
    ("2a_pure_15", "Produce a detailed 12-section architectural and engineering analysis of long-span suspension and cable-stayed bridges: aerodynamic flutter, tuned mass dampers, stay-cable vibration control, deep caisson foundations, orthotropic steel decks, concrete creep and shrinkage, seismic base isolation, corrosion protection, wind-tunnel testing, structural health sensor networks, incremental launching, and century-scale inspection planning. Target 3,000+ words."),
    ("2a_pure_16", "Write a comprehensive 12-section exposition on classical and modern robotic manipulation: forward/inverse kinematics, Jacobian singularities, rigid-body dynamics, impedance and admittance control, grasp wrench-closure geometry, tactile sensor transduction, motion planning via RRT* and trajectory optimization, sim-to-real domain randomization, bimanual coordination, deformable-object modeling, safety torque limiting, and warehouse deployment benchmarks. Target 3,000+ words."),
    ("2a_pure_17", "Draft a thorough 12-section guide to modern speech processing and acoustic modeling: vocal-tract physics, STFT/Mel filterbanks, pitch tracking, dereverberation and beamforming, HMM-GMM legacy pipelines, CTC and RNN-T alignment, self-supervised acoustic encoders, speaker diarization, prosody modeling, neural vocoders, streaming latency budgets, and multilingual low-resource adaptation. Aim for 3,000+ non-repetitive words."),
    ("2a_pure_18", "Compose a detailed 12-section treatise on orbital mechanics and deep-space mission design: two-body Keplerian orbits, perturbation theory, Hohmann and bi-elliptic transfers, patched-conic gravity assists, Lagrange-point halo orbits, low-thrust electric propulsion, aerobraking corridors, deep-space optical comms, radiation-hardened avionics, thermal radiator balance, autonomous optical navigation, and planetary protection protocols. Target 3,000+ words."),
    ("2a_pure_19", "Write a comprehensive 12-section systems book chapter on video codecs and streaming delivery: color spaces and chroma subsampling, intra/inter macroblock prediction, motion estimation search, DCT/integer transforms, entropy coding (CABAC/ANS), in-loop deblocking, rate-distortion optimization, hierarchical B-frames, adaptive bitrate ABR algorithms, CMAF low-latency packaging, CDN edge caching, and perceptual quality metrics. Target 3,000+ words."),
    ("2a_pure_20", "Produce an exhaustive 12-section analytical guide to ecological restoration of degraded watersheds: hydrology baselines, sediment transport mechanics, riparian canopy reconstruction, invasive species control, wetland denitrification, dam removal hydraulics, fish passage engineering, soil biochar amendment, drone LiDAR monitoring, community governance models, drought contingency planning, and multi-decade biodiversity indicators. Target 3,000+ non-repetitive words."),
)

STRUCTURED_2A_MT_PURE_TOPICS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "2a_mt_pure_01",
        "GPU Speculative Decoding Systems for Long-Context Language Models",
        (
            "System architecture and target-draft execution flow",
            "GPU memory hierarchy, KV-cache footprint, and bandwidth ceilings",
            "Drafting algorithms: autoregressive trees vs block diffusion",
            "Mathematical derivation of expected accepted tokens and speedup",
            "Failure modes at long context: attention dilution and positional drift",
            "Draft scheduling, verification batching, and kernel fusion pseudocode",
            "Quantization and KV-cache compression trade-offs",
            "Cross-generation hardware scaling (Ampere, Hopper, Blackwell)",
            "Speculative decoding under dynamic sequence lengths and preemption",
            "Profiling methodology, roofline modeling, and bottleneck attribution",
            "Serving engine integration and SLA-aware draft-length adaptation",
            "Comparative design trade-offs across target model scales",
            "End-to-end integration case study on a 32K-context serving cluster",
            "Failure postmortems and open research directions",
        ),
    ),
    (
        "2a_mt_pure_02",
        "Designing a Fault-Tolerant Distributed Storage Engine from First Principles",
        (
            "Write-ahead logging, crash recovery, and durability invariants",
            "LSM-tree layout, memtables, SSTables, and compaction strategies",
            "Raft consensus, leader election, and log replication safety",
            "Snapshot isolation, MVCC garbage collection, and conflict detection",
            "Tail-latency mitigation, hedged requests, and I/O scheduling",
            "Erasure coding vs replication durability and repair bandwidth",
            "Geo-replication topologies, quorum sizing, and clock skew",
            "Observability: distributed tracing, storage metrics, and SLOs",
            "Chaos testing, fault injection, and formal invariant checking",
            "Capacity planning, write amplification, and hardware sizing",
            "Security hardening: encryption at rest, mTLS, and tenant isolation",
            "Zero-downtime online migration and schema evolution strategies",
            "End-to-end integration case study: multi-region metadata cluster",
            "Production failure postmortems and open systems research problems",
        ),
    ),
    (
        "2a_mt_pure_03",
        "Transformer Attention Mechanisms and Positional Encodings",
        (
            "Scaled dot-product attention and numerical stability derivations",
            "Multi-head, multi-query, and grouped-query attention geometry",
            "KV caching mechanics and incremental decode memory traffic",
            "FlashAttention tiling, online softmax, and IO-aware algorithms",
            "Sinusoidal positional embeddings and absolute position limits",
            "Rotary Position Embeddings (RoPE) and relative frequency spectra",
            "ALiBi linear biases and additive distance penalties",
            "YaRN, NTK-aware scaling, and long-context extrapolation theory",
            "Multimodal 3D M-RoPE for unified text, image, and video tokens",
            "Attention sinks, massive activations, and softmax dilution effects",
            "Sparse, sliding-window, and block-wise attention patterns",
            "Linear attention and state-space hybrid architectures",
            "End-to-end integration case study: extending a VLM from 4K to 32K context",
            "Diagnostic failure postmortems and open theoretical questions",
        ),
    ),
    (
        "2a_mt_pure_04",
        "Urban Transit Infrastructure Across East Asia, Europe, and North America",
        (
            "Governance models, public agencies, and capital funding structures",
            "Signaling automation, CBTC, and headway optimization",
            "Integrated fare systems, contactless ticketing, and equity policy",
            "Tunneling geology, TBM selection, and underground risk mitigation",
            "Station architecture, passenger flow modeling, and transfer design",
            "Freight-passenger corridor conflicts and priority dispatching",
            "Climate resilience: floodproofing, heat stress, and drainage design",
            "Land-value capture, transit-oriented development, and zoning",
            "Accessibility engineering, universal design, and wayfinding",
            "Maintenance economics, lifecycle asset renewal, and reliability",
            "Cybersecurity for rail control systems and passenger data",
            "Future automation, driverless retrofits, and modal integration",
            "End-to-end integration case study: regional rail-metro trunk line",
            "Major project failure postmortems and open policy research questions",
        ),
    ),
    (
        "2a_mt_pure_05",
        "Modern Ahead-of-Time Optimizing Compilers to SIMD Machine Code",
        (
            "Lexing, error recovery, and deterministic tokenization pipelines",
            "Parsing strategies, concrete syntax trees, and precedence handling",
            "AST lowering, desugaring, and typed intermediate representations",
            "SSA construction, dominance frontiers, and phi-node elimination",
            "Type inference, constraint solving, and monomorphization",
            "Escape analysis, stack promotion, and allocation elision",
            "Loop transformations: tiling, unrolling, fusion, and vectorization",
            "Alias analysis, points-to graphs, and memory dependence testing",
            "Instruction selection, DAG matching, and cost-model tuning",
            "Graph-coloring and linear-scan register allocation",
            "Link-time optimization, devirtualization, and dead-code stripping",
            "Profile-guided optimization and feedback-directed layout",
            "End-to-end integration case study: compiling a GEMM micro-kernel",
            "Miscompilation failure postmortems and open compiler research directions",
        ),
    ),
    (
        "2a_mt_pure_06",
        "Ocean Thermohaline Circulation and Atmospheric Weather Coupling",
        (
            "Water-mass formation, buoyancy loss, and deep convection sites",
            "Salinity dynamics, freshwater forcing, and brine rejection",
            "Coriolis forcing, Ekman transport, and geostrophic balance",
            "Western boundary currents, vorticity budgets, and eddy shedding",
            "Coastal and equatorial upwelling zones and nutrient coupling",
            "El Nino-Southern Oscillation feedbacks and teleconnections",
            "Deep-ocean carbon sequestration and biological pump kinetics",
            "Paleoclimate proxies, sediment cores, and past AMOC shifts",
            "Satellite altimetry, sea-surface height anomalies, and assimilation",
            "Autonomous Argo float networks and profiling instrumentation",
            "Coupled GCM parameterization of sub-grid ocean mixing",
            "Projection uncertainty, tipping points, and multi-model spread",
            "End-to-end integration case study: North Atlantic heat-transport anomaly",
            "Observational failure postmortems and open climate research questions",
        ),
    ),
    (
        "2a_mt_pure_07",
        "Modern Linux Kernel Internals and Systems Engineering",
        (
            "Boot sequence, firmware handoff, and early kernel initialization",
            "Virtual memory, page tables, hugepages, and page reclamation",
            "CPU scheduling evolution from CFS to EEVDF latency fairness",
            "Hardware interrupts, softirqs, threaded IRQs, and NAPI polling",
            "Virtual File System (VFS), dentry cache, and page cache writeback",
            "eBPF architecture, bytecode verification, and JIT compilation",
            "cgroups v2 resource controllers, PSI, and container isolation",
            "TCP congestion control: CUBIC, BBR, pacing, and queue disciplines",
            "io_uring asynchronous I/O rings, submission queues, and zero-copy",
            "Kernel locking primitives: spinlocks, mutexes, RCU, and seqlocks",
            "perf profiling, hardware counters, and flamegraph diagnostics",
            "Kernel live-patching, module signing, and runtime hardening",
            "End-to-end integration case study: high-throughput storage I/O path",
            "Kernel regression postmortems and open operating-systems problems",
        ),
    ),
    (
        "2a_mt_pure_08",
        "Grid-Scale Renewable Energy Integration and Power Systems",
        (
            "Solar and wind variability statistics and spatial smoothing",
            "Inverter-based resources and grid-forming control laws",
            "Pumped-hydro, lithium-iron-phosphate, and long-duration storage",
            "HVDC transmission architecture, converters, and submarine links",
            "Synchronous inertia, frequency nadir, and synthetic inertia",
            "Demand response, virtual power plants, and flexibility markets",
            "Green hydrogen electrolysis physics, compression, and economics",
            "Probabilistic generation forecasting and weather-ML pipelines",
            "Extreme-weather hardening, wildfire shutoffs, and icing protection",
            "Substation protection relays under low fault-current inverters",
            "Regulatory settlement, capacity markets, and interconnection queues",
            "Multi-decade decarbonization pathways and reliability standards",
            "End-to-end integration case study: islanded high-renewable grid",
            "Grid disturbance postmortems and open power-systems research",
        ),
    ),
    (
        "2a_mt_pure_09",
        "Cryptographic Protocol Engineering and Formal Assurance",
        (
            "Entropy sources, CSPRNG design, and seeding resilience",
            "Symmetric AEAD constructions, nonce hygiene, and tag verification",
            "Key derivation functions (HKDF), domain separation, and key schedules",
            "Elliptic-curve arithmetic, constant-time ladders, and twist safety",
            "TLS 1.3 handshake transcript, 0-RTT risks, and forward secrecy",
            "Certificate transparency logs, gossip protocols, and revocation",
            "Zero-knowledge SNARK foundations, arithmetic circuits, and soundness",
            "Threshold signatures, distributed key generation, and robustness",
            "Oblivious RAM and private information retrieval trade-offs",
            "Post-quantum lattice schemes (ML-KEM, ML-DSA) and migration",
            "Side-channel resistance: timing, cache, power, and fault attacks",
            "Formal verification with Tamarin, ProVerif, and mechanized proofs",
            "End-to-end integration case study: encrypted messaging key ratchet",
            "Historical protocol failure postmortems and open crypto questions",
        ),
    ),
    (
        "2a_mt_pure_10",
        "Precision Agriculture and Autonomous Field Robotics",
        (
            "Soil microbiome sensing, electrochemical probes, and calibration",
            "Multispectral and hyperspectral drone imaging pipelines",
            "RTK-GNSS localization, base stations, and multipath rejection",
            "SLAM and sensor fusion in unstructured orchards and canopies",
            "Hydraulic, electric, and compliant actuation for field implements",
            "Variable-rate irrigation, evapotranspiration models, and valves",
            "Plant disease detection models, domain shift, and active labeling",
            "Edge compute thermal enclosures, dust sealing, and power budgets",
            "Battery swap logistics, fleet charging, and field uptime planning",
            "Cooperative multi-robot swarm scheduling and collision avoidance",
            "Regulatory safety envelopes, geofencing, and human-in-the-loop",
            "Lifecycle economics, repairability, and farm ROI modeling",
            "End-to-end integration case study: autonomous vineyard management",
            "Field deployment failure postmortems and open agri-robotics problems",
        ),
    ),
    (
        "2a_mt_pure_11",
        "Database Query Optimization and Analytical Execution Engines",
        (
            "Relational algebra equivalences and rule-based logical rewrites",
            "Cardinality estimation: histograms, MCV lists, and correlation",
            "Probabilistic sketches: HyperLogLog, Count-Min, and sampling",
            "Join ordering via dynamic programming and greedy heuristics",
            "Hash joins, sort-merge joins, and index nested-loop trade-offs",
            "Columnar storage formats, dictionary/RLE/bit-packed compression",
            "Late materialization and predicate pushdown across storage layers",
            "Vectorized SIMD execution vs JIT query compilation",
            "Materialized views, incremental maintenance, and view matching",
            "Adaptive query execution and runtime cardinality feedback",
            "Distributed shuffling, skew mitigation, and broadcast joins",
            "Memory reservation, spill-to-disk scheduling, and operator fairness",
            "End-to-end integration case study: optimizing a 12-way star-schema query",
            "Query-plan failure postmortems and open database research questions",
        ),
    ),
    (
        "2a_mt_pure_12",
        "Medical Diagnostic Imaging Modalities and Clinical Engineering",
        (
            "X-ray physics, attenuation, and filtered back-projection CT",
            "MRI spin physics, T1/T2 relaxation, and k-space trajectories",
            "Ultrasound transducer arrays, beamforming, and Doppler imaging",
            "PET annihilation physics, coincidence timing, and TOF reconstruction",
            "Contrast agent pharmacokinetics, biodistribution, and safety",
            "Motion artifact estimation, gating, and retrospective correction",
            "Radiation dosimetry, ALARA optimization, and dose reporting",
            "DICOM interoperability, PACS storage, and metadata governance",
            "Detector electronics, photon-counting sensors, and noise models",
            "Rigid and deformable multi-modal image registration",
            "Quality assurance phantoms, calibration drift, and acceptance tests",
            "Clinical workflow integration, triage latency, and human factors",
            "End-to-end integration case study: oncology PET-CT staging pipeline",
            "Imaging failure postmortems and open biomedical engineering questions",
        ),
    ),
    (
        "2a_mt_pure_13",
        "Semiconductor Lithography and Advanced CMOS Fabrication",
        (
            "Czochralski crystal pulling, wafer slicing, and defect engineering",
            "Cleanroom airflow, AMC filtration, and particle contamination control",
            "Thermal oxidation kinetics and silicon-dioxide interface passivation",
            "DUV immersion vs EUV optics, Bragg mirrors, and pellicles",
            "Chemically amplified and metal-oxide photoresist chemistry",
            "Reactive ion etching, plasma chemistry, and high-aspect-ratio control",
            "Atomic layer deposition, precursor saturation, and conformality",
            "Chemical-mechanical planarization, slurry chemistry, and dishing",
            "FinFET to GAA nanosheet scaling, electrostatics, and parasitics",
            "Copper, cobalt, and ruthenium interconnect metallization limits",
            "Backside power delivery networks and buried power rails",
            "Yield metrology, e-beam inspection, and statistical process control",
            "End-to-end integration case study: 2nm gate-all-around SRAM cell",
            "Fab yield excursion postmortems and open semiconductor challenges",
        ),
    ),
    (
        "2a_mt_pure_14",
        "High-Frequency Numerical Weather Prediction and Storm Modeling",
        (
            "Primitive atmospheric equations and conservation properties",
            "Hydrostatic vs non-hydrostatic dynamical cores and sound waves",
            "Spectral, finite-volume, and discontinuous Galerkin discretizations",
            "Planetary boundary layer turbulence and surface-flux coupling",
            "Cloud microphysics parameterization and hail/ice phase kinetics",
            "Shortwave and longwave radiative transfer solvers",
            "Ensemble Kalman filtering, localization, and covariance inflation",
            "Satellite radiance assimilation and observation-operator bias",
            "GPU porting, halo exchanges, and mixed-precision stability",
            "Verification skill scores: CRPS, Brier, FSS, and extreme-event bias",
            "Severe convection case studies and mesoscale initiation",
            "Hybrid physics-ML downscaling and neural weather emulation",
            "End-to-end integration case study: 1-km convective storm forecast",
            "Forecast bust postmortems and open atmospheric modeling problems",
        ),
    ),
    (
        "2a_mt_pure_15",
        "Long-Span Suspension and Cable-Stayed Bridge Engineering",
        (
            "Aerodynamic flutter, vortex shedding, and deck cross-section design",
            "Tuned mass dampers and active structural vibration suppression",
            "Stay-cable rain-wind vibration, dampers, and helical fillets",
            "Deep caisson, drilled-shaft, and marine cofferdam foundations",
            "Orthotropic steel decks, fatigue cracking, and weld detailing",
            "Concrete creep, shrinkage, prestressing loss, and camber control",
            "Seismic base isolation, ductile piers, and expansion joint travel",
            "Corrosion protection, dehumidification, and marine coatings",
            "Wind-tunnel section-model and full-aeroelastic testing",
            "Structural health monitoring sensor networks and modal tracking",
            "Incremental launching, balanced cantilever, and cable-erection staging",
            "Century-scale inspection, cable replacement, and lifecycle economics",
            "End-to-end integration case study: typhoon-zone cable-stayed crossing",
            "Historical bridge failure postmortems and open structural problems",
        ),
    ),
    (
        "2a_mt_pure_16",
        "Classical and Modern Robotic Manipulation Systems",
        (
            "Forward and inverse kinematics, Lie groups, and workspace geometry",
            "Jacobian singularities, manipulability ellipsoids, and redundancy",
            "Rigid-body dynamics, recursive Newton-Euler, and Coriolis terms",
            "Impedance, admittance, and hybrid force-position control laws",
            "Grasp mechanics, friction cones, and wrench-closure synthesis",
            "Tactile sensor transduction, slip detection, and contact estimation",
            "Motion planning with RRT*, PRM, and trajectory optimization",
            "Sim-to-real transfer, contact modeling, and domain randomization",
            "Bimanual coordination, closed-chain constraints, and handover",
            "Deformable-object manipulation: cables, cloth, and soft payloads",
            "Safety torque limiting, ISO/TS 15066, and collision reaction",
            "Warehouse deployment benchmarks, cycle time, and pick recovery",
            "End-to-end integration case study: dual-arm bin-picking workcell",
            "Manipulation failure postmortems and open robotics research",
        ),
    ),
    (
        "2a_mt_pure_17",
        "Modern Speech Processing and Neural Acoustic Modeling",
        (
            "Vocal-tract acoustics, source-filter theory, and formant physics",
            "STFT, Mel filterbanks, windowing trade-offs, and phase loss",
            "Fundamental frequency (pitch) tracking and voicing estimation",
            "Dereverberation, microphone arrays, and adaptive beamforming",
            "Legacy HMM-GMM acoustic modeling and forced-alignment basics",
            "CTC and RNN-Transducer alignment, blank tokens, and decoding",
            "Self-supervised speech encoders (wav2vec, HuBERT, WavLM)",
            "Speaker diarization, embedding clustering, and overlap handling",
            "Prosody modeling: duration, stress, intonation, and emotion cues",
            "Neural vocoders: HiFi-GAN, diffusion, and codec token reconstruction",
            "Streaming latency budgets, chunked attention, and endpointing",
            "Multilingual transfer and low-resource acoustic adaptation",
            "End-to-end integration case study: real-time noisy-room ASR stack",
            "Speech failure postmortems and open audio modeling questions",
        ),
    ),
    (
        "2a_mt_pure_18",
        "Orbital Mechanics and Deep-Space Mission Design",
        (
            "Two-body Keplerian orbits, orbital elements, and anomaly solvers",
            "Perturbation theory: J2 oblateness, drag, and solar radiation",
            "Hohmann, bi-elliptic, and Lambert boundary-value transfers",
            "Patched-conic gravity assists, B-plane targeting, and V-infinity",
            "Circular restricted three-body problem and Lagrange halo orbits",
            "Low-thrust electric propulsion, spiral trajectories, and optimal control",
            "Aerobraking and aerocapture corridors and heating constraints",
            "Deep-space optical communications, link budgets, and pointing",
            "Radiation-hardened avionics, SEUs, and fault-protection state machines",
            "Thermal radiator balance, MLI blankets, and cryo boil-off",
            "Autonomous optical navigation, star trackers, and terrain relative nav",
            "Planetary protection categories, sterilization, and end-of-life disposal",
            "End-to-end integration case study: outer-planet orbiter tour",
            "Mission anomaly postmortems and open astrodynamics problems",
        ),
    ),
    (
        "2a_mt_pure_19",
        "Video Codecs and Low-Latency Streaming Delivery Systems",
        (
            "Color spaces, transfer functions, and chroma subsampling geometry",
            "Intra-frame and inter-frame block partitioning (CTU/CU/PU)",
            "Motion estimation search, sub-pixel interpolation, and skip modes",
            "DCT, DST, and integer transform quantization trade-offs",
            "Entropy coding engines: CABAC, rANS, and context modeling",
            "In-loop deblocking, SAO, and ALF restoration filters",
            "Rate-distortion optimization and perceptual lambda tuning",
            "Hierarchical B-frames, GOP structure, and random-access points",
            "Adaptive bitrate (ABR) algorithms and buffer-occupancy control",
            "CMAF chunked packaging and low-latency HLS/DASH transport",
            "CDN edge caching, origin shielding, and multi-tier fan-out",
            "Objective and perceptual quality metrics (PSNR, SSIM, VMAF)",
            "End-to-end integration case study: live 4K60 sports broadcast pipeline",
            "Streaming outage postmortems and open video-coding problems",
        ),
    ),
    (
        "2a_mt_pure_20",
        "Ecological Restoration of Degraded Watersheds",
        (
            "Hydrology baselines, flow-duration curves, and catchment water balance",
            "Sediment transport mechanics, bedload flux, and channel incision",
            "Riparian canopy reconstruction, shading, and bank-root stabilization",
            "Invasive species biology, containment thresholds, and control cycles",
            "Wetland biogeochemistry, denitrification, and nutrient retention",
            "Dam removal hydraulics, reservoir sediment release, and staging",
            "Fish passage engineering: vertical-slot ladders and nature-like ramps",
            "Soil biochar amendment, porosity recovery, and carbon accounting",
            "Drone LiDAR, photogrammetry, and geomorphic change detection",
            "Community governance, water rights, and co-management compacts",
            "Drought contingency planning, environmental flows, and storage",
            "Multi-decade biodiversity indicators and eDNA biomonitoring",
            "End-to-end integration case study: post-dam coastal river basin",
            "Restoration project failure postmortems and open ecology questions",
        ),
    ),
)


def build_2a_mt_pure_manifest() -> list[dict[str, Any]]:
    """Build 20 coherent 14-turn outline continuation prompts targeting ~10K-12K tokens."""
    rows: list[dict[str, Any]] = []
    for sample_id, title, sections in STRUCTURED_2A_MT_PURE_TOPICS:
        outline = "\n".join(f"{i}. {sec}" for i, sec in enumerate(sections, start=1))
        turns: list[str] = []
        for idx, sec in enumerate(sections, start=1):
            if idx == 1:
                prompt = (
                    f"We are writing a rigorous, cohesive 14-section technical monograph titled: "
                    f"\"{title}\".\n\n"
                    f"Full outline:\n{outline}\n\n"
                    f"Establish consistent terminology and mathematical notation that we will reuse "
                    f"throughout all 14 sections. In this turn, write ONLY Section 1: \"{sec}\" in "
                    f"exhaustive depth (target roughly 1,000-1,400 words). Include concrete derivations, "
                    f"mechanisms, and examples. Do NOT preview or write Sections 2-14 yet, and avoid repetition."
                )
            else:
                prev_refs = "Section 1" if idx == 2 else f"Sections 1-{idx - 1}"
                prompt = (
                    f"Continue the same monograph (\"{title}\") by writing ONLY Section {idx}: \"{sec}\". "
                    f"Build directly on the terminology, notation, and concrete details established in "
                    f"{prev_refs} (especially Section {idx - 1}). Target roughly 1,000-1,400 words of "
                    f"detailed, non-repetitive prose with concrete mechanisms, equations, or worked examples. "
                    f"Do NOT summarize or repeat earlier sections, and do NOT jump ahead to Section {idx + 1}."
                    if idx < len(sections)
                    else f"Conclude the same monograph (\"{title}\") by writing Section {idx}: \"{sec}\". "
                    f"Synthesize and build directly on the terminology, notation, and concrete details "
                    f"established in {prev_refs} (especially Section {idx - 1}). Target roughly 1,000-1,400 "
                    f"words of detailed, non-repetitive prose without copying earlier paragraphs."
                )
            turns.append(prompt)
        rows.append(
            {
                "sample_id": sample_id,
                "source": "structured_multiturn_outline",
                "title": title,
                "sections": list(sections),
                "turns": turns,
                "prompt": turns[0],
                "max_total_tokens": FREE_MT_MAX_TOTAL,
                "max_new_tokens_per_turn": FREE_MT_MAX_PER_TURN,
            }
        )
    return rows

STRUCTURED_2A_MM_PROMPT = (
    "Perform an exhaustive, non-repetitive 10-section analysis grounded in the video above: "
    "(1) overall setting and environment, (2) chronological sequence of events, "
    "(3) primary subjects, appearance, and roles, (4) secondary objects and spatial layout, "
    "(5) motion patterns and camera framing, (6) lighting, color palette, and texture cues, "
    "(7) observable physical interactions and cause-effect links, "
    "(8) plausible off-screen context and constraints clearly labeled as hypotheses, "
    "(9) cinematic/documentary storytelling techniques and pacing, and "
    "(10) a structured technical checklist summarizing what any viewer should verify frame by frame. "
    "Write richly and thoroughly with distinct observations in every section, targeting over 2,500 words without repeating sentences."
)

QUESTIONS_1_PURE = (
    "Based strictly on the passage immediately above (and any relevant details from the earlier document context), "
    "write a detailed, structured analytical response covering: (1) the core facts or events described in the final section, "
    "(2) key entities, mechanisms, or policy implications involved, (3) how these details connect to the broader context, "
    "and (4) potential limitations, open questions, or follow-up actions. Aim for roughly 250-350 words."
)

QUESTIONS_1_MM = (
    "First describe clearly what is visible in the video above (setting, subjects, and actions). "
    "Then, based strictly on the final text passage immediately above (and relevant context from the earlier document), "
    "write a detailed structured analysis linking the key facts, entities, and implications of the text with a brief comparison "
    "to the visual scene (noting similarities or contrasts honestly without fabricating links). Aim for roughly 250-350 words."
)

SHORT_INSTR_2B_PURE = (
    "Continue writing the long-form analytical document in a cohesive, non-repetitive, formal style consistent with everything written so far."
)

SHORT_INSTR_2B_MM = (
    "Using the attached video clip as contextual reference, continue writing the long-form analytical document in a cohesive, non-repetitive, formal style consistent with everything written so far."
)


def _download_raw_shards(raw_dir: Path) -> tuple[Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    gov_path = Path(
        hf_hub_download(
            repo_id="ccdv/govreport-summarization",
            filename="document/test-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(raw_dir / "govreport"),
        )
    )
    nar_path = Path(
        hf_hub_download(
            repo_id="deepmind/narrativeqa",
            filename="data/test-00000-of-00008.parquet",
            repo_type="dataset",
            local_dir=str(raw_dir / "narrativeqa"),
        )
    )
    return gov_path, nar_path


def _extract_clean_docs(
    gov_path: Path,
    nar_path: Path,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    gov_df = pd.read_parquet(gov_path)
    gov_cands: list[dict[str, Any]] = []
    seen_prefix: set[str] = set()
    for i, row in gov_df.iterrows():
        txt = str(row.get("report", "") or "")
        if len(txt) < 95000:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < MIN_DOC_TOKENS:
            continue
        slice_ids = ids[:MIN_DOC_TOKENS]
        rep8 = ngram_repetition_rate(slice_ids, 8)
        if rep8 >= MAX_DOC_REP8:
            continue
        sig = txt[:200]
        if sig in seen_prefix:
            continue
        seen_prefix.add(sig)
        gov_cands.append(
            {
                "doc_id": f"gov_{i:04d}",
                "source": "govreport",
                "orig_tokens": int(len(ids)),
                "rep_4": round(ngram_repetition_rate(slice_ids, 4), 5),
                "rep_8": round(rep8, 5),
                "token_ids": slice_ids,
            }
        )
        if len(gov_cands) >= TARGET_GOVREPORT * 2:
            break

    nar_df = pd.read_parquet(nar_path)
    nar_cands: list[dict[str, Any]] = []
    seen_doc_id: set[str] = set()
    for i, row in nar_df.iterrows():
        doc_obj = row.get("document")
        if not isinstance(doc_obj, dict):
            continue
        raw_did = str(doc_obj.get("id", i))
        if raw_did in seen_doc_id:
            continue
        txt = str(doc_obj.get("text", "") or "")
        if len(txt) < 95000:
            continue
        # Skip Project Gutenberg boilerplate header if present
        marker = "*** START OF"
        mpos = txt.find(marker)
        if 0 <= mpos < 5000:
            nl = txt.find("\n", mpos)
            if nl != -1:
                txt = txt[nl + 1 :].lstrip()
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < MIN_DOC_TOKENS:
            continue
        slice_ids = ids[:MIN_DOC_TOKENS]
        rep8 = ngram_repetition_rate(slice_ids, 8)
        if rep8 >= MAX_DOC_REP8:
            continue
        seen_doc_id.add(raw_did)
        nar_cands.append(
            {
                "doc_id": f"nar_{raw_did[:12]}",
                "source": "narrativeqa",
                "orig_tokens": int(len(ids)),
                "rep_4": round(ngram_repetition_rate(slice_ids, 4), 5),
                "rep_8": round(rep8, 5),
                "token_ids": slice_ids,
            }
        )
        if len(nar_cands) >= TARGET_NARRATIVEQA * 2:
            break

    gov_cands.sort(key=lambda d: (d["rep_8"], d["doc_id"]))
    nar_cands.sort(key=lambda d: (d["rep_8"], d["doc_id"]))

    picked: list[dict[str, Any]] = []
    picked.extend(gov_cands[:TARGET_GOVREPORT])
    picked.extend(nar_cands[:TARGET_NARRATIVEQA])

    if len(picked) < TARGET_POOL_SIZE:
        used = {d["doc_id"] for d in picked}
        extras = [d for d in gov_cands + nar_cands if d["doc_id"] not in used]
        extras.sort(key=lambda d: (d["rep_8"], d["doc_id"]))
        picked.extend(extras[: TARGET_POOL_SIZE - len(picked)])

    if len(picked) < TARGET_POOL_SIZE:
        raise RuntimeError(
            f"Only found {len(picked)} clean documents >= {MIN_DOC_TOKENS} tokens "
            f"(gov={len(gov_cands)}, nar={len(nar_cands)}). Need {TARGET_POOL_SIZE}."
        )

    # Interleave sources so any prefix limit (e.g. N=10 Rung 1) is balanced!
    g_pick = [d for d in picked if d["source"] == "govreport"]
    n_pick = [d for d in picked if d["source"] == "narrativeqa"]
    interleaved: list[dict[str, Any]] = []
    gi = ni = 0
    while gi < len(g_pick) or ni < len(n_pick):
        if gi < len(g_pick):
            interleaved.append(g_pick[gi])
            gi += 1
        if ni < len(n_pick):
            interleaved.append(n_pick[ni])
            ni += 1
    return interleaved[:TARGET_POOL_SIZE]


def _load_calibrated_vdc_400() -> list[dict[str, Any]]:
    cohort_path = WORKSPACE_ROOT / "results/final_v22_r5/cohort_r5.json"
    cal_path = WORKSPACE_ROOT / "results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"
    test_path = WORKSPACE_ROOT / "dataset/VideoDetailCaption/test.jsonl"
    video_root = WORKSPACE_ROOT / "dataset/VideoDetailCaption"

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    sample_ids: list[str] = list(cohort["sample_ids"])

    cal_400: dict[str, dict[str, Any]] = {}
    with cal_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if int(row.get("target_visual_tokens", -1)) == 400 and row.get("status") == "ok":
                cal_400[str(row["sample_id"])] = row

    meta_by_id: dict[str, dict[str, Any]] = {}
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sid = str(row.get("sample_id") or row.get("video_name"))
            meta_by_id[sid] = row

    videos: list[dict[str, Any]] = []
    for sid in sample_ids:
        if sid not in cal_400:
            raise RuntimeError(f"Missing target_visual_tokens=400 calibration for VDC sample {sid}")
        crow = cal_400[sid]
        act = int(crow["actual_visual_tokens"])
        if not (350 <= act <= 450):
            raise RuntimeError(f"VDC sample {sid} calibrated actual_visual_tokens={act} outside [350, 450]")
        vpath = Path(str(crow["video_path"]))
        if not vpath.is_file():
            rel = meta_by_id[sid].get("local_video_path") or meta_by_id[sid].get("video_path", "")
            vpath = video_root / str(rel)
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing video file for {sid}: {vpath}")
        meta_row = dict(meta_by_id.get(sid, {"video_name": sid, "local_video_path": str(vpath)}))
        meta_row["sample_id"] = sid
        meta_row["calibration_by_target"] = {400: crow}
        videos.append(
            {
                "video_sample_id": sid,
                "video_path": str(vpath),
                "video_root": str(video_root),
                "actual_visual_tokens": act,
                "candidate_settings": crow["candidate_settings"],
                "sample_meta": meta_row,
            }
        )
    return videos


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--only-2a-mt",
        action="store_true",
        help="Write only 2a_mt_pure_manifest.jsonl without touching doc_pool, HF downloads, or videos.",
    )
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only_2a_mt:
        m_2a_mt_pure = build_2a_mt_pure_manifest()
        out_path = out_dir / "2a_mt_pure_manifest.jsonl"
        _write_jsonl(out_path, m_2a_mt_pure)
        print(
            f"[prepare_data] Wrote {len(m_2a_mt_pure)} multi-turn topics "
            f"({len(m_2a_mt_pure[0]['turns'])} turns each) -> {out_path}",
            flush=True,
        )
        return 0

    check_free_disk_gib(out_dir, 15.0)

    doc_pool_path = out_dir / "doc_pool.json.gz"
    if doc_pool_path.is_file():
        print(f"[prepare_data] Reusing existing {doc_pool_path}", flush=True)
        with gzip.open(doc_pool_path, "rt", encoding="utf-8") as gz:
            docs = json.load(gz)["docs"]
    else:
        print("[prepare_data] Downloading GovReport & NarrativeQA test parquet shards...", flush=True)
        gov_path, nar_path = _download_raw_shards(out_dir / "raw")

        print("[prepare_data] Loading Qwen2.5-VL-3B tokenizer...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

        print("[prepare_data] Filtering clean long documents (>=26,500 tokens, rep_8 < 0.05)...", flush=True)
        docs = _extract_clean_docs(gov_path, nar_path, tokenizer)

        with gzip.open(doc_pool_path, "wt", encoding="utf-8") as gz:
            json.dump(
                {
                    "min_doc_tokens": MIN_DOC_TOKENS,
                    "max_doc_rep8": MAX_DOC_REP8,
                    "tokenizer": "Qwen/Qwen2.5-VL-3B-Instruct",
                    "docs": docs,
                },
                gz,
            )

    print("[prepare_data] Loading 25 calibrated 400-token VDC videos...", flush=True)
    videos = _load_calibrated_vdc_400()

    # Track 1-Pure: N=25
    m_1_pure = [
        {
            "sample_id": f"{d['doc_id']}",
            "doc_id": d["doc_id"],
            "source": d["source"],
            "rep_4": d["rep_4"],
            "rep_8": d["rep_8"],
            "question": QUESTIONS_1_PURE,
            "lengths": list(LENGTH_GRID_PURE),
        }
        for d in docs
    ]
    _write_jsonl(out_dir / "1_pure_manifest.jsonl", m_1_pure)

    # Track 1-MM: N=25 (paired 1-to-1 with 400-tok VDC videos)
    m_1_mm = [
        {
            "sample_id": f"{d['doc_id']}__{v['video_sample_id']}",
            "doc_id": d["doc_id"],
            "source": d["source"],
            "rep_4": d["rep_4"],
            "rep_8": d["rep_8"],
            "question": QUESTIONS_1_MM,
            "lengths": list(LENGTH_GRID_MM),
            **v,
        }
        for d, v in zip(docs, videos)
    ]
    _write_jsonl(out_dir / "1_mm_manifest.jsonl", m_1_mm)

    # Track 2A-Pure: N=20
    m_2a_pure = [
        {
            "sample_id": sid,
            "source": "structured_prompt",
            "prompt": prompt_text,
            "max_new_tokens": 4096,
        }
        for sid, prompt_text in STRUCTURED_2A_PURE_PROMPTS
    ]
    _write_jsonl(out_dir / "2a_pure_manifest.jsonl", m_2a_pure)

    # Track 2A-MT-Pure: N=20 coherent 14-turn outline continuation prompts
    m_2a_mt_pure = build_2a_mt_pure_manifest()
    _write_jsonl(out_dir / "2a_mt_pure_manifest.jsonl", m_2a_mt_pure)

    # Track 2A-MM: N=20
    m_2a_mm = [
        {
            "sample_id": f"2a_mm_{i+1:02d}__{v['video_sample_id']}",
            "source": "vdc_400_structured",
            "prompt": STRUCTURED_2A_MM_PROMPT,
            "max_new_tokens": 4096,
            **v,
        }
        for i, v in enumerate(videos[:20])
    ]
    _write_jsonl(out_dir / "2a_mm_manifest.jsonl", m_2a_mm)

    # Track 2B-Pure: N=25
    m_2b_pure = [
        {
            "sample_id": f"{d['doc_id']}",
            "doc_id": d["doc_id"],
            "source": d["source"],
            "rep_4": d["rep_4"],
            "rep_8": d["rep_8"],
            "instruction": SHORT_INSTR_2B_PURE,
            "lengths": list(LENGTH_GRID_PURE),
        }
        for d in docs
    ]
    _write_jsonl(out_dir / "2b_pure_manifest.jsonl", m_2b_pure)

    # Track 2B-MM: N=25
    m_2b_mm = [
        {
            "sample_id": f"{d['doc_id']}__{v['video_sample_id']}",
            "doc_id": d["doc_id"],
            "source": d["source"],
            "rep_4": d["rep_4"],
            "rep_8": d["rep_8"],
            "instruction": SHORT_INSTR_2B_MM,
            "lengths": list(LENGTH_GRID_MM),
            **v,
        }
        for d, v in zip(docs, videos)
    ]
    _write_jsonl(out_dir / "2b_mm_manifest.jsonl", m_2b_mm)

    n_gov = sum(1 for d in docs if d["source"] == "govreport")
    n_nar = sum(1 for d in docs if d["source"] == "narrativeqa")
    vis_toks = [v["actual_visual_tokens"] for v in videos]
    raw_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    audit = {
        "n_docs": len(docs),
        "n_govreport": n_gov,
        "n_narrativeqa": n_nar,
        "min_doc_tokens": MIN_DOC_TOKENS,
        "doc_rep8_mean": round(float(np.mean([d["rep_8"] for d in docs])), 5),
        "doc_rep8_max": round(float(max(d["rep_8"] for d in docs)), 5),
        "n_vdc_400": len(videos),
        "vdc_400_tok_min": int(min(vis_toks)),
        "vdc_400_tok_max": int(max(vis_toks)),
        "vdc_400_tok_mean": round(float(np.mean(vis_toks)), 2),
        "n_2a_pure": len(m_2a_pure),
        "n_2a_mt_pure": len(m_2a_mt_pure),
        "n_2a_mm": len(m_2a_mm),
        "raw_disk_mb": round(raw_bytes / (1024 * 1024), 2),
        "doc_ids_first10": [d["doc_id"] for d in docs[:10]],
        "sources_first10": [d["source"] for d in docs[:10]],
        "manifests": {
            "1_pure": len(m_1_pure),
            "1_mm": len(m_1_mm),
            "2a_pure": len(m_2a_pure),
            "2a_mt_pure": len(m_2a_mt_pure),
            "2a_mm": len(m_2a_mm),
            "2b_pure": len(m_2b_pure),
            "2b_mm": len(m_2b_mm),
        },
    }
    audit_path = out_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[prepare_data] DONE -> {audit_path}\n{json.dumps(audit, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
