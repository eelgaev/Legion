//! The target and its query-only assistant share the sandwich blocks and the target's caches.

use super::{AssistantParams, Gemma4Params, Hparams};
use crate::tp::{Check, Describe, Gate, Heads, Layer, Role};

impl Gemma4Params {
    pub(super) fn stack(
        &self,
        hp: &Hparams,
        d: &mut Describe<'_>,
        assistant: Option<&AssistantParams>,
    ) -> Check<()> {
        let (arch, width, queries, ff) = match assistant {
            Some(a) => ("gemma4-assistant", a.n_embd, a.n_head, &a.n_ff),
            None => ("gemma4", hp.n_embd, hp.n_head, &self.n_ff),
        };
        let width = width as u64;
        let file = u32::from(d.space);
        let layers = assistant.map_or(hp.n_layer, |a| a.n_layer);
        if layers == 0 {
            return Err(format!("{arch}: no layers"));
        }
        if assistant.is_some()
            && d.file
                .tensor("token_embd.weight")
                .is_none_or(|t| t.shape != [width, hp.n_vocab as u64])
        {
            return Err(
                "Gemma 4 assistant needs its own head with the target vocabulary size".into(),
            );
        }
        let mut input = Layer::new(d, file, layers as u32, arch);
        input.prefix.clear();
        let tokens = input.input(hp.n_embd as u64)?;
        let mut x = if assistant.is_some() {
            let residual = input.input(hp.n_embd as u64)?;
            input.rows(
                &[tokens, residual],
                &["nextn.pre_projection.weight"],
                width,
                Role::Input,
            )?
        } else {
            input.rows(&[tokens], &["token_embd.weight"], width, Role::Input)?
        };
        let ple = if assistant.is_none() && self.n_embd_per_layer > 0 {
            let names = [
                "per_layer_token_embd.weight",
                "per_layer_model_proj.weight",
                "per_layer_proj_norm.weight",
            ];
            Some(input.rows(
                &[x],
                &names,
                self.n_embd_per_layer as u64 * layers as u64,
                Role::Input,
            )?)
        } else {
            None
        };
        for (il, &rows) in ff.iter().take(layers).enumerate() {
            let target = assistant.map_or(il, |a| hp.n_layer - if a.swa[il] { 2 } else { 1 });
            let source = self.kv_source(target);
            let (head, kv) = self.kv_dims(target);
            if self.kv_dims(source) != (head, kv) {
                return Err(format!(
                    "layer {target}: KV shape differs from layer {source}"
                ));
            }
            let heads = Heads {
                n: queries as u64,
                n_kv: kv as u64,
                width: head as u64,
                gate: Gate::None,
            };
            let mut l = Layer::new(d, file, il as u32, arch).local_counts();
            let a = l.norm(x, "attn_norm.weight")?;
            let a = l.cached_attention(a, width, heads, source as u32)?;
            let a = l.norm(a, "post_attention_norm.weight")?;
            x = l.write(a, x)?;
            let h = l.norm(x, "ffn_norm.weight")?;
            let mut f = l.glu(h, width, rows as u64)?;
            if assistant.is_none()
                && l.d
                    .file
                    .tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
                    .is_some()
            {
                f = l.norm(f, "post_ffw_norm_1.weight")?;
                let h = l.norm(x, "pre_ffw_norm_2.weight")?;
                let h = l.router(x, h)?;
                let r = l.gated_experts(h, width, hp.n_expert as u64)?;
                let r = l.norm(r, "post_ffw_norm_2.weight")?;
                f = l.add(f, r)?;
            }
            let f = l.norm(f, "post_ffw_norm.weight")?;
            x = l.write(f, x)?;
            if let Some(pl) = ple {
                let t = l.rows(
                    &[x, pl],
                    &["inp_gate.weight", "proj.weight"],
                    width,
                    Role::Ffn,
                )?;
                let t = l.norm(t, "post_norm.weight")?;
                x = l.write(t, x)?;
            }
            if assistant.is_some()
                || l.d
                    .file
                    .tensor(&format!("blk.{il}.layer_output_scale.weight"))
                    .is_some()
            {
                x = l.rows(&[x], &["layer_output_scale.weight"], width, Role::Join)?;
            }
        }
        let mut out = Layer::new(d, file, layers as u32 + 1, arch);
        out.prefix.clear();
        let x = out.norm(x, "output_norm.weight")?;
        let head = if assistant.is_none() && out.d.file.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        out.rows(&[x], &[head], hp.n_vocab as u64, Role::Head)?;
        if assistant.is_some() {
            out.rows(
                &[x],
                &["nextn.post_projection.weight"],
                hp.n_embd as u64,
                Role::Head,
            )?;
        }
        Ok(())
    }
}

/// Every attention and dense down projection sums, including the assistant's.
/// Equal local head counts alone would not establish that readers see the right cache.
pub(super) fn check(plan: &crate::tp::Plan) -> Check<()> {
    use crate::tp::{Effect, proof::Held};
    let g = &plan.global;
    let held = Held::part(&g.axes, &plan.maps);
    let mut caches = std::collections::BTreeMap::new();
    for (i, node) in g.nodes.iter().enumerate() {
        let site = node.site;
        if node.ports.sums.is_empty() || site.op == Role::Experts as u16 {
            continue;
        }
        if !plan.joins.iter().any(|j| j.producer as usize == i) {
            let what = if site.op == Role::Attention as u16 {
                "query heads"
            } else {
                "FFN rows"
            };
            return Err(format!(
                "Gemma 4 {site}: cannot split {what} across {} ranks",
                plan.ranks.len()
            ));
        }
        if site.op == Role::Attention as u16 {
            let q = node
                .ports
                .sums
                .iter()
                .flatten()
                .flatten()
                .find(|q| g.attention.contains_key(q))
                .ok_or("missing query axis")?;
            let (kv, width) = g.attention[q];
            let ranges: Vec<_> = (0..held.ranks).map(|r| held.axis(kv, r)).collect();
            if let [Effect::Read(source)] = &node.effects[..] {
                if caches.get(source) != Some(&ranges) {
                    return Err(format!(
                        "Gemma 4 {site}: query split does not match layer {source}'s KV heads"
                    ));
                }
            } else {
                caches.insert(site.slot, ranges);
            }
            if !(0..held.ranks).all(|r| {
                crate::model::core::paged::supported(
                    width as i64,
                    held.axis(*q, r)[0].len as i64,
                    held.axis(kv, r)[0].len as i64,
                )
            }) {
                return Err(format!(
                    "Gemma 4 {site}: unsupported paged head width {width}"
                ));
            }
        }
    }
    Ok(())
}
