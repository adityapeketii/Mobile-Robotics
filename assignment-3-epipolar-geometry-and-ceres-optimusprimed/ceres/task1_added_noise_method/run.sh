rm -rf build_quat/
rm -rf data/init/pose_noisy*
python make_noisy.py

mkdir -p build_quat
cd build_quat

cmake ..
make 
./extrinsic_solver_quat
