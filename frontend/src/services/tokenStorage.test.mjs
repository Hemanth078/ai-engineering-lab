import assert from "node:assert/strict";
import test from "node:test";

import { getStoredToken, setStoredToken } from "./tokenStorage.ts";

test("logout removes the stored authentication token", () => {
  const values = new Map();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key) => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, value),
      removeItem: (key) => values.delete(key),
    },
  });

  setStoredToken("test-token");
  assert.equal(getStoredToken(), "test-token");

  setStoredToken(null);
  assert.equal(getStoredToken(), null);
});
