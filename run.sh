#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
data=$(realpath -e "${1:-$root/data}")
output=$(realpath -m "${2:-$root/output}")
cd "$root"
mkdir -p "$output"
exec 9>>"$output/.run.lock"
flock -n 9 || { echo "This output directory is busy." >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GDAL_PAM_ENABLED=NO GDAL_NUM_THREADS=1 PROJ_NETWORK=OFF

aois=(JAX_004 JAX_068 JAX_165 JAX_214 JAX_260 OMA_288 OMA_315 IARPA_001 IARPA_002 IARPA_003)
for aoi in "${aois[@]}"; do
    steps=5000
    if [[ "$aoi" == IARPA_* ]]; then steps=10000; fi
    echo "Training $aoi ($steps iterations)"

    camera="$data/$aoi/Pinhole_K"
    if [[ ! -s "$camera/cam.json" || ! -s "$camera/scene.json" || ! -s "$camera/points3D.ply" ||
          ! -s "$camera/train.txt" || ! -s "$camera/test.txt" ]]; then
        python process_camra/RPC_to_camera.py --root_dir "$data/$aoi" --scale 1
    fi
    python train.py -s "$data/$aoi" -m "$output/$aoi" --aoi_id "$aoi" --eval \
        --iterations "$steps" --seed 0
done
