# Isolated, internal-only Linux bridge for the entire testbed.
#
# It has no physical ports (no uplink) and no address or gateway on the host, so
# nothing attached to it has a route off the Proxmox node: no external egress from
# the testbed or the attacker tooling. This is the primary containment control. The
# Proxmox host's management interface is separate and is not bridged here. See
# infra/README.md ("Containment model").

resource "proxmox_network_linux_bridge" "isolated" {
  node_name = var.node_name
  name      = var.isolated_bridge
  comment   = "Isolated MTD testbed (no uplink / no external egress)"
  autostart = true
}
