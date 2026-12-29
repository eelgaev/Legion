// A fetch for a request whose upload matters: the same Response, sent with XMLHttpRequest, the
// only browser API that says how much of the body has left and when all of it has. The response
// headers can't tell: the server runs the vision tower before it sends them.
// Tested by node --test tests/web_waiting.test.mjs.

/**
 * POSTs `body` and resolves with a streaming Response at the headers, as fetch does. Rejects (or
 * fails the body) with an AbortError after `signal`, a TypeError when the connection drops.
 * `onProgress(fraction)` runs while the body is sent, `onSent()` once when all of it is.
 */
export function postWithUpload(url, { headers, body, signal, onProgress, onSent }) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const xhr = new XMLHttpRequest();
    const encoder = new TextEncoder();
    let stream = null; // the response body's controller, from the headers on
    let read = 0; // how much of responseText went into it
    let over = false;
    const abort = () => xhr.abort();
    const end = (err) => {
      if (over) return;
      over = true;
      signal.removeEventListener("abort", abort);
      if (!err) stream.close();
      else if (stream) stream.error(err);
      else reject(err);
    };
    const pump = () => {
      if (over || !stream) return;
      const text = xhr.responseText;
      if (text.length > read) stream.enqueue(encoder.encode(text.slice(read)));
      read = text.length;
    };
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.upload.onload = () => onSent();
    xhr.onreadystatechange = () => {
      if (xhr.readyState !== 2 || over) return; // 2: the headers are here
      const source = {
        start: (c) => (stream = c),
        cancel() {
          over = true; // the reader is done with it: nothing left to report
          signal.removeEventListener("abort", abort);
          xhr.abort();
        },
      };
      resolve(new Response(new ReadableStream(source), { status: xhr.status, statusText: xhr.statusText }));
    };
    xhr.onprogress = pump;
    xhr.onload = () => {
      pump();
      end();
    };
    xhr.onerror = () => end(new TypeError("network error"));
    xhr.onabort = () => end(new DOMException("The request was aborted.", "AbortError"));
    signal.addEventListener("abort", abort);
    xhr.open("POST", url);
    for (const [name, value] of Object.entries(headers)) xhr.setRequestHeader(name, value);
    xhr.send(body);
  });
}
