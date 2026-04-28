# Architecture Plan: End-to-End Patch Clamp Data ML Pipeline

This document outlines the phased implementation plan for an automated pipeline that takes patch clamp data via a local web interface, runs Hugging Face models, and subsequently runs NeuroInverter/DL4neurons to validate results.

## User Review Required

---

## 🏗️ Overall Architecture

1. **Ingestion & Storage (Lab Server + NAS):** A local web server accepts file uploads, preprocesses them, and stores the results on a NAS.
2. **Model Execution (Lab Server):** The backend pulls a private model from Hugging Face, executes it on the preprocessed data, and outputs predicted ion channel conductances and voltage traces.
3. **Simulation & Validation (Lab Server / Docker):** A modernized, non-SLURM version of `DL4neurons2` runs inside a Docker container to simulate the predicted channels. The resulting voltage traces are then plotted side-by-side with the experimental ones.

---

## 🚀 Execution Stages and Verification

### Stage 1: Webserver & Data Ingestion (Dockerized)
**Goal:** Develop the architecture for the web server that accepts data, preprocesses it, and stores it in the NAS.

- **Tasks:**
  - Create a web server module (e.g., using FastAPI or Streamlit).
  - Add endpoints/interface to handle file uploads from any PC on the local network.
  - Implement preprocessing logic on the backend.
  - Configure the backend so the output points correctly to the mounted NAS server.
  - Write a `Dockerfile` and `docker-compose.yml` to containerize the web server, allowing you to easily spin it up and map the NAS volume.

- **Check/Verification (Gate 1):** 
  - [ ] Spin up the Docker container on a test port.
  - [ ] Upload a test data payload via the web interface.
  - [ ] Verify that the data is correctly received, preprocessed, and stored in the designated NAS directory.
  - *Must explicitly pass before continuing to Stage 2.*

### Stage 2: Hugging Face Model Inference
**Goal:** Integrate the Hugging Face model execution into the backend.

- **Tasks:**
  - Standardize authentication to the Hugging Face private repository.
  - Add backend logic to pull the pre-trained model directly from Hugging Face (`transformers` or `huggingface_hub`).
  - Run the model predictions using the preprocessed data from the NAS.
  - Output and save the generated voltage traces and Ion Channel conductances.

- **Check/Verification (Gate 2):**
  - [ ] Trigger the inference pipeline using the previously preprocessed data.
  - [ ] Confirm the model successfully authenticates and downloads from the private Hugging Face repo.
  - [ ] Validate that the voltage traces and ion channel conductance files are correctly formatted and saved.
  - *Must explicitly pass before continuing to Stage 3.*

### Stage 3: NeuroInverter & DL4neurons Simulation (Normal Server)
**Goal:** Adapt the existing DL4neurons scripts (currently written for NERSC `sbatch`/`srun`) to run on a normal lab server via Docker, then compare predicted vs. experimental results.

- **Tasks:**
  - Fork/clone `roybens/DL4neurons2` or an equivalent required NEURON simulation codebase.
  - Analyze the existing `BBP_multi_exp_submit.sh` and `BBP_sbatch_exp.sh` to extract the `run.py` arguments. 
  - Rewrite these scripts to use standard bash loops and local local execution via `docker run` instead of SLURM (`sbatch`/`srun`) and Shifter.
  - Pass the generated CSV ion channel conductances from Stage 2 as input parameters (similar to `--param-file $path` in the old SLURM scripts).
  - Execute the NEURON simulation in the Docker container.
  - Create a post-processing plotting script to load the experimental voltage traces and the predicted NEURON voltage traces, rendering them side-by-side.

- **Check/Verification (Gate 3):**
  - [ ] Run the new modernized bash script passing the generated ion conductance CSVs.
  - [ ] Confirm the DL4neurons simulation successfully runs to completion inside the Docker image without any SLURM dependency errors.
  - [ ] Verify the overlay plots are generated properly demonstrating the experimental vs predicted traces.
