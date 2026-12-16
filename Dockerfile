# Reproducible multi-architecture CUDA 13.1 artifact container for Paper #3
# (`p384-ed448-subwarp-rho`: NIST P-384, Ed448 Goldilocks, BLS12-381 G1).
#
# Build (no GPU required; compiles sm_86;sm_89;sm_120 under -Werror and runs
# all CPU-only CTest & Python offline verifiers at image build time):
#   docker build -t p384-subwarp-rho:latest .
#
# Full GPU verification:
#   docker run --rm --gpus all p384-subwarp-rho:latest
#
# Full Phase 3 workstation campaign (< 4 h on 188 SM Blackwell Max-Q):
#   docker run --rm --gpus all -v "$PWD/results:/workspace/p384-ed448-subwarp-rho/results" \
#     p384-subwarp-rho:latest bash scripts/run_workstation_campaign.sh --skip-ncu

FROM nvidia/cuda:13.1.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/usr/local/cuda/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        bc \
        build-essential \
        ca-certificates \
        cmake \
        git \
        ninja-build \
        openssl \
        python3 \
        python3-cryptography \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/p384-ed448-subwarp-rho
COPY . .

# Multi-arch zero-warning (-Werror) out-of-tree build in /var/tmp
RUN cmake -S . -B /var/tmp/p384_docker_build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
        -DP384_ENABLE_PTXAS_VERBOSE=ON \
        -DP384_ENABLE_BMI2_ADX=ON \
        -DP384_BUILD_TESTS=ON \
    && cmake --build /var/tmp/p384_docker_build --parallel

# Build-time CPU-only & offline cryptographic verification (immune to python -O)
RUN ctest --test-dir /var/tmp/p384_docker_build -R "cpu_only|cpu_baseline" --output-on-failure \
    && python3 scripts/verify_curves_384_448.py \
    && python3 -O scripts/verify_curves_384_448.py \
    && python3 scripts/verify_primality_certs.py \
    && python3 -O scripts/verify_primality_certs.py \
    && python3 scripts/verify_kangaroo_keys.py \
           results/phase2_kangaroo_rtx5090.json \
           results/phase2_kangaroo_rtx5090_ext56.json \
           results/phase3_kangaroo_maxq.json \
           results/phase3_kangaroo_holdout64_maxq.json \
    && python3 -O scripts/verify_kangaroo_keys.py \
           --profile holdout64_15 \
           results/phase3_kangaroo_holdout64_maxq.json \
           --disjoint-from results/phase2_kangaroo_rtx5090.json results/phase2_kangaroo_rtx5090_ext56.json results/phase3_kangaroo_maxq.json \
    && python3 -O scripts/verify_independent_thirdparty.py --require-holdout \
    && python3 -O scripts/verify_prop1_4cycles.py \
    && python3 -O scripts/verify_cycle_censoring.py \
    && python3 -O scripts/verify_escape_kick_reentry.py \
    && /var/tmp/p384_docker_build/sim_escape_kick --self-test \
    && python3 scripts/security_bounds_model.py \
    && python3 -O scripts/security_bounds_model.py \
    && python3 scripts/verify_paper_tables.py \
    && python3 -O scripts/verify_paper_tables.py \
    && python3 scripts/hash_results.py --verify \
    && python3 -O scripts/check_privacy.py --strict-filenames --skip-git-history

# Default runtime entrypoint: full GPU + offline verification suite
CMD ["bash", "-euo", "pipefail", "-c", "\
    ctest --test-dir /var/tmp/p384_docker_build --output-on-failure && \
    python3 scripts/verify_curves_384_448.py && \
    python3 -O scripts/verify_curves_384_448.py && \
    python3 scripts/verify_primality_certs.py && \
    python3 -O scripts/verify_primality_certs.py && \
    python3 scripts/verify_kangaroo_keys.py \
        results/phase2_kangaroo_rtx5090.json \
        results/phase2_kangaroo_rtx5090_ext56.json \
        results/phase3_kangaroo_maxq.json \
        results/phase3_kangaroo_holdout64_maxq.json && \
    python3 -O scripts/verify_kangaroo_keys.py \
        --profile holdout64_15 \
        results/phase3_kangaroo_holdout64_maxq.json \
        --disjoint-from results/phase2_kangaroo_rtx5090.json results/phase2_kangaroo_rtx5090_ext56.json results/phase3_kangaroo_maxq.json && \
    python3 -O scripts/verify_independent_thirdparty.py --require-holdout && \
    python3 -O scripts/verify_prop1_4cycles.py && \
    python3 -O scripts/verify_cycle_censoring.py && \
    python3 -O scripts/verify_escape_kick_reentry.py && \
    /var/tmp/p384_docker_build/sim_escape_kick --self-test && \
    python3 scripts/security_bounds_model.py && \
    python3 -O scripts/security_bounds_model.py && \
    python3 scripts/verify_paper_tables.py && \
    python3 -O scripts/verify_paper_tables.py && \
    python3 scripts/hash_results.py --verify"]
