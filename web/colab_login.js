import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const COLAB_NODE_ID = "ColabRemoteConfiguration";
const STATUS_ROUTE = "/remote/colab/status";
const LOGIN_START_ROUTE = "/remote/colab/login/start";
const LOGIN_COMPLETE_ROUTE = "/remote/colab/login/complete";
const LOGIN_CANCEL_ROUTE = "/remote/colab/login/cancel";
const LOGOUT_ROUTE = "/remote/colab/logout";
const LOGIN_LABEL = "Login to Google Colab";
// The widget's name is a fixed key. The account appears only in its display
// label, because names are what serializers and graph sync key values by.
const ACCOUNT_WIDGET_NAME = "colab_account";

/** The last account status, kept in memory only and never on a node. */
let accountStatus = null;

/** Return JSON or raise the server's diagnostic. */
async function requestJson(route, options = {}) {
  const response = await api.fetchApi(route, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `${response.status} ${response.statusText}`);
  }
  return payload;
}

/** POST one JSON body. */
function postJson(route, body = {}) {
  return requestJson(route, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** Every Colab configuration node in the current graph. */
function colabNodes() {
  return (app.graph?._nodes ?? []).filter((node) => node.comfyClass === COLAB_NODE_ID);
}

/** Set the account button's display label on one node. */
function setLoginState(node, label) {
  if (!node?.__colabLoginWidget) return;
  node.__colabLoginWidget.label = label;
  app.graph?.setDirtyCanvas?.(true, true);
}

/** Shorten a long address so the button label fits the node. */
function shortEmail(email) {
  return email.length > 24 ? `${email.slice(0, 23)}…` : email;
}

/** Return the button label for one server status payload. */
function statusLabel(status) {
  if (status?.connected) {
    return status.email ? `Sign out of Colab (${shortEmail(status.email)})` : "Sign out of Google Colab";
  }
  if (status && status.installed === false) {
    return `${LOGIN_LABEL} (installs the Colab CLI)`;
  }
  return LOGIN_LABEL;
}

/** Apply one account status to every Colab node, since the account is shared. */
function applyStatusToAllNodes(status) {
  accountStatus = status;
  for (const node of colabNodes()) setLoginState(node, statusLabel(status));
}

/** Refresh the shared sign-in state without starting a sign-in. */
async function refreshStatus(node, refresh = false) {
  try {
    const status = await postJson(`${STATUS_ROUTE}${refresh ? "?refresh=1" : ""}`);
    applyStatusToAllNodes(status);
  } catch (error) {
    setLoginState(node, `Colab: ${String(error?.message ?? error)}`);
  }
}

/** Apply compact inline styling. */
function applyStyles(element, styles) {
  Object.assign(element.style, styles);
  return element;
}

/** Return one plain element with text content. */
function textElement(tag, text, styles = {}) {
  const element = applyStyles(document.createElement(tag), styles);
  element.textContent = text;
  return element;
}

/** Build the authorization-code dialog's elements. */
function buildCodeDialog(authorizationUrl) {
  const dialog = applyStyles(document.createElement("dialog"), {
    border: "1px solid #666",
    borderRadius: "0.6rem",
    background: "var(--comfy-menu-bg, #222)",
    color: "inherit",
    maxWidth: "34rem",
    padding: "1.25rem",
  });
  const form = applyStyles(document.createElement("form"), { display: "grid", gap: "1rem" });
  const link = document.createElement("a");
  link.href = authorizationUrl;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = "Open the Google sign-in page again";
  const input = applyStyles(document.createElement("input"), {
    boxSizing: "border-box",
    padding: "0.55rem",
    width: "100%",
  });
  input.type = "text";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.required = true;
  input.placeholder = "Authorization code";
  const errorText = textElement("p", "", { color: "#ff8d8d", margin: "0", minHeight: "1.2rem" });
  const actions = applyStyles(document.createElement("div"), {
    display: "flex",
    gap: "0.75rem",
    justifyContent: "flex-end",
  });
  const cancel = textElement("button", "Cancel");
  cancel.type = "button";
  const submit = textElement("button", "Sign in");
  submit.type = "submit";
  actions.append(cancel, submit);
  form.append(
    textElement("h2", "Sign in to Google Colab", { margin: "0" }),
    textElement(
      "p",
      "Approve access in the Google window that just opened. Google then shows an authorization code: copy it and paste it here.",
      { margin: "0" },
    ),
    link,
    input,
    errorText,
    actions,
  );
  dialog.append(form);
  return { dialog, form, input, errorText, cancel, submit };
}

/** Close and remove the dialog, clearing the code field first. */
function destroyDialog(parts) {
  parts.input.value = "";
  parts.dialog.close();
  parts.dialog.remove();
}

/** Abandon the sign-in on the server and close the dialog. */
function cancelSignIn(node, parts) {
  destroyDialog(parts);
  setLoginState(node, LOGIN_LABEL);
  void postJson(LOGIN_CANCEL_ROUTE).catch(() => undefined);
}

/** Send the pasted code to the waiting CLI and report the result. */
async function submitCode(event, node, parts) {
  event.preventDefault();
  parts.submit.disabled = true;
  parts.errorText.textContent = "Signing in…";
  try {
    const status = await postJson(LOGIN_COMPLETE_ROUTE, { code: parts.input.value.trim() });
    if (!status.connected) {
      throw new Error(status.detail || "Sign-in did not complete. Click Login to try again.");
    }
    destroyDialog(parts);
    applyStatusToAllNodes(status);
  } catch (error) {
    parts.errorText.textContent = String(error?.message ?? error);
    parts.submit.disabled = false;
  }
}

/** Show the code dialog for one started sign-in. */
function showCodeDialog(node, authorizationUrl) {
  const parts = buildCodeDialog(authorizationUrl);
  document.body.append(parts.dialog);
  parts.cancel.addEventListener("click", () => cancelSignIn(node, parts));
  parts.dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    cancelSignIn(node, parts);
  });
  parts.form.addEventListener("submit", (event) => void submitCode(event, node, parts));
  parts.dialog.showModal();
  parts.input.focus();
}

/** Install the CLI when needed and start Google sign-in from the node button. */
async function startColabLogin(node) {
  if (node.__colabLoginBusy) return;
  // Open the window synchronously with the click so browsers do not block it.
  const popup = window.open("about:blank", "comfy-modal-colab-login", "popup,width=600,height=760");
  node.__colabLoginBusy = true;
  setLoginState(node, "Colab: Preparing sign-in (may install the CLI)…");
  try {
    const result = await postJson(LOGIN_START_ROUTE);
    if (result.authorization_url) {
      if (popup) {
        popup.location.href = result.authorization_url;
      }
      setLoginState(node, "Colab: Waiting for authorization code…");
      showCodeDialog(node, result.authorization_url);
    } else {
      popup?.close();
      applyStatusToAllNodes(result);
    }
  } catch (error) {
    popup?.close();
    setLoginState(node, `Colab: ${String(error?.message ?? error)}`);
  } finally {
    node.__colabLoginBusy = false;
  }
}

/** Stop this ComfyUI's Colab runtimes and sign the CLI out of Google. */
async function signOutOfColab(node) {
  const account = accountStatus?.email ? ` (${accountStatus.email})` : "";
  const confirmed = window.confirm(
    `Sign out of Google Colab${account}?\n\nColab runtimes this ComfyUI started will be stopped first.`,
  );
  if (!confirmed) return;
  setLoginState(node, "Colab: Signing out…");
  try {
    applyStatusToAllNodes(await postJson(LOGOUT_ROUTE));
  } catch (error) {
    setLoginState(node, `Colab: ${String(error?.message ?? error)}`);
  }
}

/** Sign in, or sign out when the CLI already holds a Google account. */
async function onAccountButton(node) {
  if (node.__colabLoginBusy) return;
  if (!accountStatus?.connected) {
    await startColabLogin(node);
    return;
  }
  node.__colabLoginBusy = true;
  try {
    await signOutOfColab(node);
  } finally {
    node.__colabLoginBusy = false;
  }
}

/** Keep the account control out of every serialized form of the node. */
function stripAccountWidget(serialized) {
  if (serialized?.widgets_values_named) {
    delete serialized.widgets_values_named[ACCOUNT_WIDGET_NAME];
  }
}

/** Attach the non-serialized Login control to one Colab configuration node. */
function decorateColabNode(node) {
  if (node?.comfyClass !== COLAB_NODE_ID || node.__colabLoginWidget) return;
  const loginWidget = node.addWidget(
    "button",
    ACCOUNT_WIDGET_NAME,
    null,
    () => void onAccountButton(node),
    { serialize: false },
  );
  loginWidget.serialize = false;
  loginWidget.label = accountStatus ? statusLabel(accountStatus) : LOGIN_LABEL;
  node.__colabLoginWidget = loginWidget;
  const previousOnSerialize = node.onSerialize;
  node.onSerialize = function onSerialize(serialized) {
    previousOnSerialize?.call(this, serialized);
    stripAccountWidget(serialized);
  };
  void refreshStatus(node);
}

app.registerExtension({
  name: "Comfy.RemoteExecution.ColabLogin",

  async nodeCreated(node) {
    decorateColabNode(node);
  },

  async loadedGraphNode(node) {
    decorateColabNode(node);
  },

  async afterConfigureGraph() {
    for (const node of colabNodes()) decorateColabNode(node);
  },
});
