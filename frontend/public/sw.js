/*
 * BeanHealth service worker — makes the app installable and keeps its shell
 * (pages, scripts, styles, icons) available offline.
 *
 * Privacy: only same-origin GET requests are cached. The analysis API is on
 * another origin and photo uploads are POSTs, so photos and results are never
 * stored here. /_verify (local test images) is never cached.
 */
const VERSION = "bh-shell-v1";
const PRECACHE = ["/", "/gaze", "/patient", "/offline.html", "/manifest.json",
                  "/icons/icon-192.png", "/icons/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(VERSION)
      .then((c) => Promise.allSettled(PRECACHE.map((u) => c.add(u))))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

const STATIC = /^\/(_next\/static|icons|eye-atlas|fonts)\//;

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;          // API, CDN models: straight to network
  if (url.pathname.startsWith("/_verify/")) return;

  if (req.mode === "navigate") {
    // Pages: network first (always the latest build), the cached copy offline.
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(VERSION).then((c) => c.put(url.pathname, copy));
          }
          return res;
        })
        .catch(async () => (await caches.match(url.pathname)) || (await caches.match("/offline.html"))),
    );
    return;
  }

  if (STATIC.test(url.pathname)) {
    // Hashed build assets and icons never change under one name: cache first.
    event.respondWith(
      caches.match(req).then((hit) => hit || fetch(req).then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(VERSION).then((c) => c.put(req, copy));
        }
        return res;
      })),
    );
  }
});
