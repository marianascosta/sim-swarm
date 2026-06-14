Usage

On the brand-new GPU control node:

sudo bash install_gpu_control.sh

The control script installs the NVIDIA driver if needed, installs the NVIDIA Container Toolkit, installs K3s as the server, verifies that K3s detected the NVIDIA runtime, installs the NVIDIA Kubernetes device plugin, installs the KubeRay operator, and prints the node token at the end.

If the NVIDIA driver is newly installed, the script may stop with exit code 20 and ask for a reboot. After reboot:

sudo bash install_gpu_control.sh

On each new GPU worker node:

sudo bash install_gpu_worker.sh <CONTROL_IP> <NODE_TOKEN> <UNIQUE_NODE_NAME>

Example:

sudo bash install_gpu_worker.sh <CONTROL_IP> '<NODE_TOKEN>' simbay-gpu-worker-01