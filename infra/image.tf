# Download the pinned Ubuntu 22.04 LTS cloud image so VM disks can be created from
# it with import_from. The content type is 'import' because a disk's import_from
# source must be of type 'images' or 'import' (VM creation rejects an 'iso' file).
# So image_datastore must be root-writable (use 'local', not a squashed network
# share) and have the 'Import' content role enabled, and the stored file_name must
# end in .qcow2: the 'import' role rejects a .img extension, and the Ubuntu cloud
# .img is in qcow2 format. The image is pulled once from the provisioning host; the
# testbed VMs never reach the internet.

resource "proxmox_download_file" "ubuntu_cloud" {
  content_type = "import"
  datastore_id = var.image_datastore
  node_name    = var.node_name
  url          = var.ubuntu_image_url
  file_name    = var.ubuntu_image_filename
  overwrite    = false
}
