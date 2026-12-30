/* =====================================================================
   NOVA AI — Supabase Authentication Frontend Controller
   Handles Login, Sign Up, Forgot/Reset Password, Google OAuth,
   Session Verification, Protected Dashboard Gate & Secure Logout
   ===================================================================== */

(() => {
  "use strict";

  const AUTH_PATHS = {
    login: "/login",
    signup: "/signup",
    forgot: "/forgot-password",
    reset: "/reset-password",
  };

  const state = {
    config: {
      configured: false,
      auth_required: true,
      google_oauth_enabled: false,
      password_min_length: 8,
    },
    user: null,
    recoveryToken: null,
    currentView: "login",
    onAuthenticated: null,
    onLoggedOut: null,
  };

  const $ = (id) => document.getElementById(id);

  function notify(message, type = "info", duration = 3600) {
    const container = $("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(16px)";
      setTimeout(() => toast.remove(), 220);
    }, duration);
  }

  function showAlert(id, message, type = "error") {
    const el = $(id);
    if (!el) return;
    if (!message) {
      el.className = "auth-alert hidden";
      el.textContent = "";
      return;
    }
    el.className = `auth-alert ${type}`;
    el.textContent = message;
  }

  function clearAlerts() {
    showAlert("loginAlert", "");
    showAlert("signupAlert", "");
    showAlert("forgotAlert", "");
    showAlert("resetAlert", "");
  }

  function setFieldError(inputId, errorId, message) {
    const input = $(inputId);
    const err = $(errorId);
    if (input) input.classList.toggle("invalid", Boolean(message));
    if (err) {
      err.textContent = message || "";
      err.classList.toggle("visible", Boolean(message));
    }
  }

  function setButtonLoading(btnId, loading, busyLabel) {
    const btn = $(btnId);
    if (!btn) return;
    const label = btn.querySelector(".btn-label");
    if (loading) {
      if (!btn.dataset.defaultLabel && label) btn.dataset.defaultLabel = label.textContent;
      if (label && busyLabel) label.textContent = busyLabel;
      btn.classList.add("loading");
      btn.disabled = true;
    } else {
      if (label && btn.dataset.defaultLabel) label.textContent = btn.dataset.defaultLabel;
      btn.classList.remove("loading");
      btn.disabled = false;
    }
  }

  function isValidEmail(email) {
    return /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(String(email || "").trim());
  }

  function evaluatePasswordStrength(password) {
    const pw = String(password || "");
    if (!pw) return { level: 0, text: "Use 8+ chars with letters & numbers" };
    let score = 0;
    if (pw.length >= 8) score++;
    if (pw.length >= 12) score++;
    if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score++;
    if (/\d/.test(pw) || /[^A-Za-z0-9]/.test(pw)) score++;
    const clamped = Math.max(1, Math.min(4, score));
    const labels = ["", "Weak", "Fair", "Good", "Strong"];
    const hints = [
      "",
      "Add more length & variety",
      "Add uppercase, numbers or symbols",
      "Almost there — add a symbol",
      "Great password security",
    ];
    return { level: clamped, text: `${labels[clamped]} • ${hints[clamped]}` };
  }

  function updateStrengthMeter(password, meterId, textId) {
    const meter = $(meterId);
    const label = $(textId);
    if (!meter) return;
    const result = evaluatePasswordStrength(password);
    meter.setAttribute("data-level", String(result.level));
    if (label) label.textContent = result.text;
  }

  function switchView(view, updateUrl = true) {
    if (!AUTH_PATHS[view]) view = "login";
    state.currentView = view;
    clearAlerts();

    document.querySelectorAll(".auth-view").forEach((el) => {
      el.classList.toggle("active", el.id === `auth-view-${view}`);
    });

    if (updateUrl && window.history && window.history.replaceState) {
      window.history.replaceState(null, "", AUTH_PATHS[view]);
    }

    // Focus first visible input for smooth keyboard UX
    const firstInput = document.querySelector(`#auth-view-${view} input`);
    if (firstInput) setTimeout(() => firstInput.focus(), 60);
  }

  function showAuthPortal(view = "login", message = "", type = "warning") {
    const loading = $("authLoadingOverlay");
    const portal = $("authPortal");
    const appShell = document.querySelector(".app-shell");
    if (loading) loading.classList.add("hidden");
    if (appShell) appShell.classList.add("hidden");
    if (portal) portal.classList.remove("hidden");
    switchView(view, false);

    if (!state.config.configured && state.config.auth_required) {
      showAlert(
        `${view}Alert`,
        "Supabase authentication is not configured yet. Add SUPABASE_URL and SUPABASE_ANON_KEY to your environment variables.",
        "warning"
      );
    } else if (message) {
      showAlert(`${view}Alert`, message, type);
    }
  }

  function showDashboard(user) {
    state.user = user;
    const loading = $("authLoadingOverlay");
    const portal = $("authPortal");
    const appShell = document.querySelector(".app-shell");
    if (loading) loading.classList.add("hidden");
    if (portal) portal.classList.add("hidden");
    if (appShell) appShell.classList.remove("hidden");

    renderUserProfile(user);

    // Return browser URL cleanly to root if user arrived via /login or /signup
    if (
      window.history &&
      window.history.replaceState &&
      Object.values(AUTH_PATHS).includes(window.location.pathname)
    ) {
      window.history.replaceState(null, "", "/");
    }

    if (typeof state.onAuthenticated === "function") {
      state.onAuthenticated(user);
    }
  }

  function getInitials(name, email) {
    const source = (name || email || "N").trim();
    const parts = source.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
    return source.slice(0, 2).toUpperCase();
  }

  function renderUserProfile(user) {
    const card = $("userProfileCard");
    if (!card || !user) return;
    card.classList.remove("hidden");
    const nameEl = $("userProfileName");
    const emailEl = $("userProfileEmail");
    const avatarEl = $("userProfileAvatar");

    if (nameEl) nameEl.textContent = user.full_name || "NOVA User";
    if (emailEl) emailEl.textContent = user.email || "";
    if (avatarEl) {
      if (user.avatar_url && user.avatar_url.startsWith("https://")) {
        avatarEl.innerHTML = "";
        const img = document.createElement("img");
        img.src = user.avatar_url;
        img.alt = user.full_name || "User avatar";
        img.referrerPolicy = "no-referrer";
        avatarEl.appendChild(img);
      } else {
        avatarEl.textContent = getInitials(user.full_name, user.email);
      }
    }
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      const msg =
        (Array.isArray(data.detail) && data.detail[0]?.msg) ||
        data.detail ||
        data.message ||
        `Request failed (${res.status})`;
      throw new Error(String(msg).replace(/^Value error,\s*/i, ""));
    }
    return data;
  }

  function parseHashParams() {
    const raw = (window.location.hash || "").replace(/^#/, "");
    if (!raw) return null;
    const params = new URLSearchParams(raw);
    if (!params.get("access_token") && !params.get("error_description") && !params.get("error")) {
      return null;
    }
    return params;
  }

  function initialViewFromPath() {
    const path = window.location.pathname.toLowerCase();
    if (path === "/signup") return "signup";
    if (path === "/forgot-password") return "forgot";
    if (path === "/reset-password") return "reset";
    return "login";
  }

  // ---------- Form Handlers ----------
  async function handleLoginSubmit(e) {
    e.preventDefault();
    clearAlerts();
    const email = ($("loginEmail").value || "").trim();
    const password = $("loginPassword").value || "";
    const rememberMe = Boolean($("loginRemember").checked);

    let ok = true;
    if (!isValidEmail(email)) {
      setFieldError("loginEmail", "loginEmailError", "Please enter a valid email address.");
      ok = false;
    } else {
      setFieldError("loginEmail", "loginEmailError", "");
    }
    if (!password) {
      setFieldError("loginPassword", "loginPasswordError", "Please enter your password.");
      ok = false;
    } else {
      setFieldError("loginPassword", "loginPasswordError", "");
    }
    if (!ok) return;

    setButtonLoading("loginSubmitBtn", true, "Signing in…");
    try {
      const data = await postJson("/api/auth/login", {
        email,
        password,
        remember_me: rememberMe,
      });
      notify(`Welcome back, ${data.user?.full_name || "friend"}!`, "success");
      showDashboard(data.user);
    } catch (err) {
      showAlert("loginAlert", err.message, "error");
    } finally {
      setButtonLoading("loginSubmitBtn", false);
    }
  }

  async function handleSignupSubmit(e) {
    e.preventDefault();
    clearAlerts();
    const fullName = ($("signupName").value || "").trim();
    const email = ($("signupEmail").value || "").trim();
    const password = $("signupPassword").value || "";
    const confirmPassword = $("signupConfirmPassword").value || "";
    const acceptedTerms = Boolean($("signupTerms").checked);

    let ok = true;
    if (fullName.length < 2) {
      setFieldError("signupName", "signupNameError", "Please enter your full name.");
      ok = false;
    } else {
      setFieldError("signupName", "signupNameError", "");
    }
    if (!isValidEmail(email)) {
      setFieldError("signupEmail", "signupEmailError", "Please enter a valid email address.");
      ok = false;
    } else {
      setFieldError("signupEmail", "signupEmailError", "");
    }
    if (password.length < 8) {
      setFieldError("signupPassword", "signupPasswordError", "Password must be at least 8 characters.");
      ok = false;
    } else {
      setFieldError("signupPassword", "signupPasswordError", "");
    }
    if (confirmPassword !== password) {
      setFieldError("signupConfirmPassword", "signupConfirmError", "Passwords do not match.");
      ok = false;
    } else {
      setFieldError("signupConfirmPassword", "signupConfirmError", "");
    }
    if (!acceptedTerms) {
      showAlert("signupAlert", "Please accept the Terms and Conditions to continue.", "error");
      ok = false;
    }
    if (!ok) return;

    setButtonLoading("signupSubmitBtn", true, "Creating account…");
    try {
      const data = await postJson("/api/auth/signup", {
        full_name: fullName,
        email,
        password,
        confirm_password: confirmPassword,
        accepted_terms: acceptedTerms,
      });

      if (data.requires_email_confirmation) {
        showAlert(
          "signupAlert",
          data.message || "Account created! Check your email to verify your address before signing in.",
          "success"
        );
        notify("Verification email sent!", "success", 4500);
        $("signupForm").reset();
        updateStrengthMeter("", "signupStrengthMeter", "signupStrengthText");
      } else {
        notify("Account created! Welcome to NOVA AI.", "success");
        showDashboard(data.user);
      }
    } catch (err) {
      showAlert("signupAlert", err.message, "error");
    } finally {
      setButtonLoading("signupSubmitBtn", false);
    }
  }

  async function handleForgotSubmit(e) {
    e.preventDefault();
    clearAlerts();
    const email = ($("forgotEmail").value || "").trim();
    if (!isValidEmail(email)) {
      setFieldError("forgotEmail", "forgotEmailError", "Please enter a valid email address.");
      return;
    }
    setFieldError("forgotEmail", "forgotEmailError", "");

    setButtonLoading("forgotSubmitBtn", true, "Sending link…");
    try {
      const data = await postJson("/api/auth/forgot-password", { email });
      showAlert(
        "forgotAlert",
        data.message || "If an account exists for that email, a password reset link has been sent.",
        "success"
      );
      notify("Password reset link requested", "success");
    } catch (err) {
      showAlert("forgotAlert", err.message, "error");
    } finally {
      setButtonLoading("forgotSubmitBtn", false);
    }
  }

  async function handleResetSubmit(e) {
    e.preventDefault();
    clearAlerts();
    const newPassword = $("resetPassword").value || "";
    const confirmPassword = $("resetConfirmPassword").value || "";

    if (!state.recoveryToken) {
      showAlert("resetAlert", "Missing or expired reset link. Request a new password reset email.", "error");
      return;
    }
    if (newPassword.length < 8) {
      setFieldError("resetPassword", "resetPasswordError", "Password must be at least 8 characters.");
      return;
    }
    setFieldError("resetPassword", "resetPasswordError", "");
    if (confirmPassword !== newPassword) {
      setFieldError("resetConfirmPassword", "resetConfirmError", "Passwords do not match.");
      return;
    }
    setFieldError("resetConfirmPassword", "resetConfirmError", "");

    setButtonLoading("resetSubmitBtn", true, "Updating password…");
    try {
      const data = await postJson("/api/auth/reset-password", {
        access_token: state.recoveryToken,
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      state.recoveryToken = null;
      notify("Password updated! Please sign in.", "success", 4200);
      showAuthPortal("login", data.message || "Password updated. Sign in with your new password.", "success");
    } catch (err) {
      showAlert("resetAlert", err.message, "error");
    } finally {
      setButtonLoading("resetSubmitBtn", false);
    }
  }

  function handleGoogleOAuth() {
    if (!state.config.configured) {
      notify("Add SUPABASE_URL and SUPABASE_ANON_KEY to enable Google sign-in.", "error", 4500);
      return;
    }
    window.location.href = "/api/auth/oauth/google";
  }

  async function logout() {
    try {
      await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
    } catch {
      // Clear local UI state regardless
    }
    state.user = null;
    if (typeof state.onLoggedOut === "function") {
      state.onLoggedOut();
    }
    const card = $("userProfileCard");
    if (card) card.classList.add("hidden");
    showAuthPortal("login", "You have been signed out safely.", "success");
    notify("Signed out successfully", "info", 2400);
  }

  function bindAuthUI() {
    // View navigation links
    document.querySelectorAll("[data-auth-switch]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        switchView(btn.dataset.authSwitch);
      });
    });

    // Show/hide password toggles
    document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = $(btn.dataset.togglePw);
        if (!input) return;
        const showing = input.type === "text";
        input.type = showing ? "password" : "text";
        btn.setAttribute("aria-label", showing ? "Show password" : "Hide password");
        const eyeOpen = btn.querySelector(".icon-eye-open");
        const eyeClosed = btn.querySelector(".icon-eye-closed");
        if (eyeOpen) eyeOpen.classList.toggle("hidden", !showing);
        if (eyeClosed) eyeClosed.classList.toggle("hidden", showing);
      });
    });

    // Password strength live updates
    const signupPw = $("signupPassword");
    if (signupPw) {
      signupPw.addEventListener("input", () => {
        updateStrengthMeter(signupPw.value, "signupStrengthMeter", "signupStrengthText");
      });
    }
    const resetPw = $("resetPassword");
    if (resetPw) {
      resetPw.addEventListener("input", () => {
        updateStrengthMeter(resetPw.value, "resetStrengthMeter", "resetStrengthText");
      });
    }

    // Forms
    const loginForm = $("loginForm");
    if (loginForm) loginForm.addEventListener("submit", handleLoginSubmit);
    const signupForm = $("signupForm");
    if (signupForm) signupForm.addEventListener("submit", handleSignupSubmit);
    const forgotForm = $("forgotForm");
    if (forgotForm) forgotForm.addEventListener("submit", handleForgotSubmit);
    const resetForm = $("resetForm");
    if (resetForm) resetForm.addEventListener("submit", handleResetSubmit);

    // Google OAuth buttons
    ["googleLoginBtn", "googleSignupBtn"].forEach((id) => {
      const btn = $(id);
      if (btn) btn.addEventListener("click", handleGoogleOAuth);
    });

    // Logout button in sidebar
    const logoutBtn = $("logoutBtn");
    if (logoutBtn) logoutBtn.addEventListener("click", logout);
  }

  async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetch(url, { credentials: "same-origin", ...options, signal: controller.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  async function init(callbacks = {}) {
    state.onAuthenticated = callbacks.onAuthenticated || null;
    state.onLoggedOut = callbacks.onLoggedOut || null;
    bindAuthUI();

    try {
      const cfgRes = await fetchWithTimeout("/api/auth/config", {}, 15000);
      if (cfgRes.ok) {
        state.config = await cfgRes.json();
      }
    } catch {
      // keep defaults
    }

    // Check URL hash for OAuth callback or password recovery link
    const hashParams = parseHashParams();
    if (hashParams) {
      const accessToken = hashParams.get("access_token");
      const refreshToken = hashParams.get("refresh_token");
      const flowType = hashParams.get("type");
      const errDesc = hashParams.get("error_description") || hashParams.get("error");

      // Immediately clear sensitive tokens from browser URL bar
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, "", window.location.pathname);
      }

      if (errDesc) {
        showAuthPortal("login", errDesc, "error");
        return false;
      }

      if (flowType === "recovery" && accessToken) {
        state.recoveryToken = accessToken;
        showAuthPortal("reset");
        return false;
      }

      if (accessToken) {
        try {
          const data = await postJson("/api/auth/session", {
            access_token: accessToken,
            refresh_token: refreshToken || null,
            remember_me: true,
          });
          notify("Signed in with Google!", "success");
          showDashboard(data.user);
          return true;
        } catch (err) {
          showAuthPortal("login", err.message, "error");
          return false;
        }
      }
    }

    // Verify existing HttpOnly session cookie
    try {
      const meRes = await fetchWithTimeout("/api/auth/me", {}, 15000);
      if (meRes.ok) {
        const me = await meRes.json();
        if (me.authenticated && me.user) {
          showDashboard(me.user);
          return true;
        }
      }
    } catch {
      // proceed to login screen
    }

    showAuthPortal(initialViewFromPath());
    return false;
  }

  function handleUnauthorized() {
    if (!state.config.auth_required) return;
    showAuthPortal("login", "Your session expired. Please sign in again.", "warning");
  }

  window.NovaAuth = {
    init,
    logout,
    handleUnauthorized,
    getUser: () => state.user,
    isAuthRequired: () => Boolean(state.config.auth_required),
  };
})();
