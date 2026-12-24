set -eu
root=$PWD/../mvpdeps/mitsuba
g++ -std=c++17 -shared -fPIC -fopenmp -O3 -march=native -I"$root/include" mvp.cpp -L"$root" -Wl,-rpath,"$root" -lembree3 -o outputs/mvp01/trace.so
