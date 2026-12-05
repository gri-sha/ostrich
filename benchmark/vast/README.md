# Running on vast.ai

Every rented machine gets the same environment from the image `ghcr.io/gri-sha/ostrich-bench:cu13`
(CUDA 13.2 + cuDNN + nvcc, the `bench-cu13` packages already installed in `/opt/venv`).
It is built from [`docker/Dockerfile`](../../docker/Dockerfile) by GitHub Actions.

## Once

1. Copy `.env.example` to `.env` at the root of the repo and fill in the API key and the ssh key.
   `.env` is gitignored and never copied to the machines.
2. Add the public ssh key to the vast.ai account (https://cloud.vast.ai/manage-keys/).
3. Create a template on vast.ai: image `ghcr.io/gri-sha/ostrich-bench:cu13`, launch type SSH (direct), disk 60 GB.

## Rent a machine

CUDA 13 needs a host driver >= 580 and a GPU from Turing on (compute capability >= 7.5):

```sh
uvx vastai search offers 'cuda_vers>=13.0 compute_cap>=750 reliability>0.98 inet_down>500 disk_space>=60'
```

Then start the template on the chosen offer, from the website or with `uvx vastai create instance`.

## Use it

```sh
benchmark/vast/remote.sh list       # running instances
benchmark/vast/remote.sh examples   # copy the repo, run the example notebooks, copy them back with their outputs
benchmark/vast/remote.sh ssh        # shell on the machine, the repo is in /workspace/ostrich
benchmark/vast/remote.sh stop       # destroy the instance, otherwise it keeps costing money
```

With several running instances, add the instance id: `benchmark/vast/remote.sh ssh 12345678`.

`push` copies the local repo as it is, uncommitted changes included, so there is no need to commit before trying something.
For interactive work, VS Code Remote-SSH works too: open `/workspace/ostrich` and choose the `/opt/venv` kernel.
