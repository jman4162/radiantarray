# openEMS 0.37.0 with its Python bindings, for the scripts in this folder.
#
#   docker build -t radiantarray-openems:0.37.0 .
#
# run.py mounts a run folder at /sim and calls openems_run.py in it. That script needs numpy and
# the openEMS bindings, and nothing from radiantarray.

FROM ubuntu:24.04

# Tag v0.37.0 of openEMS-Project.
ARG OPENEMS_COMMIT=974294ba7d812ef5a46a4760593057aee7ce6866

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
    libhdf5-dev libvtk9-dev libboost-all-dev libcgal-dev libtinyxml-dev \
    qtbase5-dev libvtk9-qt-dev \
    python3 python3-dev python3-pip python3-venv \
    python3-numpy python3-h5py cython3 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/thliebig/openEMS-Project.git /opt/openEMS-Project \
    && cd /opt/openEMS-Project \
    && git checkout "$OPENEMS_COMMIT" \
    && git submodule update --init --recursive

RUN cd /opt/openEMS-Project && ./update_openEMS.sh /opt/openEMS --python

# update_openEMS.sh --python installs the bindings into this environment.
ENV PATH=/opt/openEMS/venv/bin:/opt/openEMS/bin:$PATH

WORKDIR /sim
ENTRYPOINT ["/opt/openEMS/venv/bin/python"]
