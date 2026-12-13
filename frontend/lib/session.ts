import { useSyncExternalStore } from "react";

const key = "forgemind-session";
const eventName = "forgemind-session-change";

function subscribe(onChange: () => void) {
  window.addEventListener(eventName, onChange);
  return () => window.removeEventListener(eventName, onChange);
}

export function useSessionToken() {
  return useSyncExternalStore(subscribe, () => sessionStorage.getItem(key) ?? "", () => null);
}

export function setSessionToken(token: string) {
  if (token) sessionStorage.setItem(key, token);
  else sessionStorage.removeItem(key);
  window.dispatchEvent(new Event(eventName));
}
