//! Vendor and product: `/sys/class/dmi/id`, on POWER the device tree.

use std::path::Path;

use super::read as file;
use crate::submission::clean;

/// The family of an IBM 8335-GT* (POWER9 with V100s on NVLink).
pub const AC922: &str = "AC922";

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Board {
    pub vendor: Option<String>,
    pub product: Option<String>,
    pub family: Option<String>,
}

pub fn read(root: &Path) -> Board {
    let dmi = |name: &str| file(root, &format!("sys/class/dmi/id/{name}")).and_then(|s| clean(&s));
    if let Some(product) = dmi("product_name") {
        return Board {
            vendor: dmi("sys_vendor"),
            product: Some(product),
            family: dmi("product_family"),
        };
    }
    // A self-built PC: the vendor left the system's name empty, the mainboard has one.
    if let Some(product) = dmi("board_name") {
        return Board {
            vendor: dmi("board_vendor").or_else(|| dmi("sys_vendor")),
            product: Some(product),
            family: None,
        };
    }
    let product = file(root, "proc/device-tree/model").and_then(|s| clean(&s));
    let ibm = file(root, "proc/device-tree/compatible").is_some_and(|c| c.starts_with("ibm,"));
    let ac922 = product.as_ref().is_some_and(|p| p.contains("8335-GT"));
    Board {
        vendor: ibm.then(|| "IBM".into()),
        family: ac922.then(|| AC922.into()),
        product,
    }
}
