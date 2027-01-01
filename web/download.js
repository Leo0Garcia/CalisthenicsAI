// Downloads files and says how far along they all are together.
//
// sizes: { address: bytes }. They have to be known beforehand, because a server only gives the
// size of a compressed file before it is unpacked. show(share) gets a number from 0 to 1.
export function downloader(sizes, show) {
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  let got = 0;
  return async (address) => {
    const response = await fetch(address);
    if (!response.ok) throw new Error(`${address} answered ${response.status}`);
    const reader = response.body.getReader();
    const parts = [];
    for (let part; !(part = await reader.read()).done; ) {
      parts.push(part.value);
      got += part.value.length;
      show(Math.min(1, got / total));
    }
    return new Uint8Array(await new Blob(parts).arrayBuffer());
  };
}

// What the page needs, in bytes, with and without a graphics chip.
export const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const READER = { "models/rtmpose-s-26.onnx": 22793379 };
export const NEEDS = {
  webgpu: { [`${RUNTIME}ort-wasm-simd-threaded.asyncify.wasm`]: 28747738, "models/yolo26s-pose.onnx": 41717467, ...READER },
  wasm: { [`${RUNTIME}ort-wasm-simd-threaded.wasm`]: 14848852, "models/yolo26n-pose.onnx": 11984192, ...READER },
};
