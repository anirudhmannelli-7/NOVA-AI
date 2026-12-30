// NOVA AI Service Worker — Lightweight PWA shell caching
const CACHE_NAME = "nova-ai-shell-v1";
const STATIC_ASSETS = [
  "/static/style.css",
  "/static/auth.css",
  "/static/app.js",
  "/static/auth.js",
  "/static/manifest.json",
  "/static/assets/nova-orb.svg",
  "/static/assets/nova-logo.jpg",
  "/static/assets/bg-wallpaper.jpg"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS).catch(() => {}))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);

  // Never cache API calls, auth endpoints, or non-GET requests
  if (req.method !== "GET" || url.pathname.startsWith("/api/")) {
    return;
  }

  // Network-first for HTML & app scripts so updates show up immediately
  if (req.mode === "navigate" || url.pathname.endsWith(".js") || url.pathname.endsWith(".css")) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
          return res;
        })
        .catch(() => caches.match(req))
    );
    return;
  }

  // Cache-first for images/icons
  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        const clone = res.clone();
        caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
        return res;
      });
    })
  );
});
