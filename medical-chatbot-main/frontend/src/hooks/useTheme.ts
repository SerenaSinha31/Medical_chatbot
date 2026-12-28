import { useCallback, useEffect, useState } from "react";
import type { ColorScheme } from "../types/api";

function normalizeScheme(value: string | null): ColorScheme {
  if (value === "light" || value === "dark") return value;
  return "light dark";
}

function readStoredScheme(): ColorScheme {
  try {
    return normalizeScheme(localStorage.getItem("color-scheme"));
  } catch {
    return "light dark";
  }
}

function writeScheme(scheme: ColorScheme): void {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = scheme;
  }
  try {
    if (scheme === "light dark") {
      localStorage.removeItem("color-scheme");
    } else {
      localStorage.setItem("color-scheme", scheme);
    }
  } catch {
    // Ignore storage restriction errors
  }
}

export function useTheme() {
  const [colorScheme, setColorSchemeState] = useState<ColorScheme>(() => readStoredScheme());

  const setColorScheme = useCallback((next: ColorScheme) => {
    setColorSchemeState(next);
    writeScheme(next);
  }, []);

  useEffect(() => {
    writeScheme(colorScheme);
  }, [colorScheme]);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key === "color-scheme") {
        const next = normalizeScheme(event.newValue);
        setColorSchemeState(next);
        const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
        if (meta) meta.content = next;
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  return { colorScheme, setColorScheme };
}
