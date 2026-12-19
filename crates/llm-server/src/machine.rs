//! What this server can run, in the shape the page reads to enable or
//! refuse a backend. The browser builds the same shape for itself
//! (frontend/machine.js), so one check serves Local and Remote.
//!
//! The field names are the ones agreed for hmmly-compute's `MachineReport`;
//! when that crate lands on main these types are replaced by it.

use serde::Serialize;

use crate::gpu_actor::HealthInfo;

#[derive(Serialize)]
pub struct Reason {
    pub code: &'static str,
    pub text: String,
}

#[derive(Serialize)]
pub struct Role {
    pub supported: bool,
    pub reason: Option<Reason>,
}

impl Role {
    fn yes() -> Self {
        Self { supported: true, reason: None }
    }
    fn no(code: &'static str, text: &str) -> Self {
        Self { supported: false, reason: Some(Reason { code, text: text.into() }) }
    }
}

#[derive(Serialize)]
pub struct Device {
    pub name: String,
    /// "discrete", "integrated", "virtual", "software" or "unknown".
    pub adapter: &'static str,
    /// What the device holds, when it can say.
    pub memory_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct BackendCaps {
    pub backend: &'static str,
    pub train: Role,
    pub infer: Role,
    pub devices: Vec<Device>,
    pub compute_class: Option<String>,
}

#[derive(Serialize)]
pub struct Host {
    pub kind: &'static str,
    pub name: &'static str,
    pub version: &'static str,
}

#[derive(Serialize)]
pub struct MachineReport {
    pub host: Host,
    pub backends: Vec<BackendCaps>,
}

fn adapter_kind(device_type: &str) -> &'static str {
    match device_type {
        "DiscreteGpu" => "discrete",
        "IntegratedGpu" => "integrated",
        "VirtualGpu" => "virtual",
        "Cpu" => "software",
        _ => "unknown",
    }
}

/// The report for a server whose actor runs `health`'s backend. Generation
/// runs on the server's CPU whichever backend trains: a GPU backend trains
/// but does not generate, so only CPU is offered for inference. CPU training
/// is not implemented.
pub fn report(health: &HealthInfo) -> MachineReport {
    let active = health.backend.to_ascii_lowercase();
    let software = health.is_software;
    let mut backends = Vec::new();
    for name in ["cuda", "wgpu"] {
        let running = (name == "cuda") == (active == "cuda");
        let (train, infer) = if !running {
            (
                Role::no("other", "this server runs another backend"),
                Role::no("other", "this server runs another backend"),
            )
        } else if software {
            (
                Role::no("software_adapter", "the adapter is a software renderer"),
                Role::no("software_adapter", "the adapter is a software renderer"),
            )
        } else {
            (Role::yes(), Role::no("not_implemented", "generation runs on the server's CPU"))
        };
        backends.push(BackendCaps {
            backend: name,
            train,
            infer,
            devices: if running {
                vec![Device {
                    name: health.adapter.clone(),
                    adapter: if software { "software" } else { adapter_kind(&health.device_type) },
                    memory_bytes: health.memory_bytes,
                }]
            } else {
                Vec::new()
            },
            compute_class: if running { health.compute_class.clone() } else { None },
        });
    }
    backends.push(BackendCaps {
        backend: "cpu",
        train: Role::no("not_implemented", "training runs on a GPU"),
        infer: Role::yes(),
        devices: Vec::new(),
        compute_class: None,
    });
    MachineReport { host: Host { kind: "server", name: "llm-server", version: env!("CARGO_PKG_VERSION") }, backends }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn health(backend: &str, software: bool) -> HealthInfo {
        HealthInfo {
            kernel_variant: None,
            compute_class: Some("pascal".into()),
            adapter: "card".into(),
            backend: backend.into(),
            device_type: "DiscreteGpu".into(),
            is_software: software,
            memory_bytes: Some(8 << 30),
        }
    }

    fn find<'a>(r: &'a MachineReport, name: &str) -> &'a BackendCaps {
        r.backends.iter().find(|b| b.backend == name).unwrap()
    }

    #[test]
    fn a_cuda_server_trains_and_generates_on_cuda_only() {
        let r = report(&health("CUDA", false));
        assert!(find(&r, "cuda").train.supported && !find(&r, "cuda").infer.supported);
        assert_eq!(find(&r, "cuda").compute_class.as_deref(), Some("pascal"));
        assert!(!find(&r, "wgpu").train.supported);
        assert!(find(&r, "cpu").infer.supported && !find(&r, "cpu").train.supported);
        for b in &r.backends {
            assert_eq!(b.train.supported, b.train.reason.is_none(), "a refusal always says why: {}", b.backend);
            assert_eq!(b.infer.supported, b.infer.reason.is_none(), "{}", b.backend);
        }
    }

    #[test]
    fn a_software_adapter_is_refused_with_its_reason() {
        let r = report(&health("Vulkan", true));
        let wgpu = find(&r, "wgpu");
        assert!(!wgpu.train.supported);
        assert_eq!(wgpu.train.reason.as_ref().unwrap().code, "software_adapter");
    }

    #[test]
    fn the_device_reports_its_memory() {
        let r = report(&health("CUDA", false));
        assert_eq!(find(&r, "cuda").devices[0].memory_bytes, Some(8 << 30));
    }
}
