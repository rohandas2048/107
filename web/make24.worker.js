/* Web Worker that runs the make24 JS engine off the main thread.
 *
 * Used as the fallback when the Python backend is not reachable (e.g. on GitHub
 * Pages). Keeps the UI responsive during solves, hard-mode searches, and traces.
 * The page posts {id, path, body}; we reply {id, data} or {id, error}.
 */
importScripts("make24.js");

self.onmessage = async (e) => {
  const { id, path, body } = e.data;
  try {
    const data = await self.LocalApi.handle(path, body);
    self.postMessage({ id, data });
  } catch (err) {
    // Mirror the server: hand errors back as {error} inside a 200-style payload.
    self.postMessage({ id, data: { error: String((err && err.message) || err) } });
  }
};
