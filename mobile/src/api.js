import Constants from 'expo-constants';
import { File } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';

// The API server runs on the same laptop as Metro, so reuse Metro's host.
const DEV_HOST = Constants.expoConfig?.hostUri?.split(':')[0];
export const DEFAULT_SERVER = `http://${DEV_HOST ?? 'localhost'}:8000`;

const MAX_SIDE = 1600;

// Library images can be HEIC or very large; the server needs a reasonably sized JPEG.
export async function toUploadJpeg({ uri, width, height }) {
  const context = ImageManipulator.manipulate(uri);
  if (Math.max(width, height) > MAX_SIDE) {
    context.resize(width >= height ? { width: MAX_SIDE } : { height: MAX_SIDE });
  }
  const image = await context.renderAsync();
  return image.saveAsync({ format: SaveFormat.JPEG, compress: 0.9 });
}

async function request(server, path, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let response;
    try {
      response = await fetch(`${server}${path}`, { ...options, signal: controller.signal });
    } catch {
      throw new Error(
        `Can't reach the server at ${server}. Check that it is running and that both devices are on the same Wi-Fi.`
      );
    }
    if (!response.ok) throw new Error(`The server replied with error ${response.status}.`);
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

export function checkServer(server) {
  return request(server, '/health', {}, 4000);
}

export function detectDefects(server, uri, confidence) {
  const form = new FormData();
  form.append('file', new File(uri));
  return request(server, `/detect?conf=${confidence}`, { method: 'POST', body: form }, 30000);
}
