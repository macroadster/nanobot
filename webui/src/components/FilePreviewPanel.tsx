import { useCallback, useEffect, useRef, useState } from "react";
import { FilePreviewPanelView, type FilePreviewPanelState } from "@/components/FilePreviewPanelView";
import { ApiError, fetchFilePreview } from "@/lib/api";
import { isWebappPagePath } from "@/lib/webapp-preview";
import type { FilePreviewPayload } from "@/lib/types";

interface FilePreviewPanelProps {
  sessionKey: string;
  path: string;
  token: string;
  loadPreview?: (path: string) => Promise<FilePreviewPayload>;
  loadPage?: (path: string) => Promise<FilePreviewPayload>;
  initialPreview?: FilePreviewPayload;
  onOpenFilePreview?: (path: string) => void;
  onResolvePath?: (path: string, canonicalPath: string) => void;
}

export function FilePreviewPanel({
  sessionKey,
  path,
  token,
  loadPreview,
  loadPage,
  initialPreview,
  onOpenFilePreview,
  onResolvePath,
}: FilePreviewPanelProps) {
  const [state, setState] = useState<FilePreviewPanelState>(() => initialPreview
    ? { status: "ready", payload: initialPreview } : { status: "loading" });
  const [page, setPage] = useState<FilePreviewPanelState>({ status: "loading" });
  const [imageOpen, setImageOpen] = useState(false);
  // Cache aging must not restart an already open preview on unrelated rerenders.
  const initialPreviewRef = useRef(initialPreview);
  initialPreviewRef.current = initialPreview;
  // Credential renewal is not a new file selection. Read the current token only
  // when a session/path/loader change actually starts another request.
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const onResolvePathRef = useRef(onResolvePath);
  onResolvePathRef.current = onResolvePath;
  const webapp = isWebappPagePath(path);

  useEffect(() => {
    let cancelled = false;
    setImageOpen(false);
    const cached = initialPreviewRef.current;
    setState(previous => cached
      ? (previous.status === "ready" && previous.payload === cached ? previous : { status: "ready", payload: cached })
      : (previous.status === "loading" ? previous : { status: "loading" }));
    (loadPreview?.(path) ?? fetchFilePreview(tokenRef.current, sessionKey, path))
      .then((payload) => {
        if (cancelled) return;
        setState(previous => previous.status === "ready" && previous.payload === payload
          ? previous : { status: "ready", payload });
        onResolvePathRef.current?.(path, payload.path);
      })
      .catch((error: unknown) => {
        if (!cancelled) setState({ status: "error",
          ...(error instanceof ApiError ? {
            message: error.message,
            routeMissing: error.status === 404 && /API route not found/i.test(error.message),
          } : {}),
        });
      });
    return () => {
      cancelled = true;
    };
  }, [path, sessionKey, loadPreview]);

  useEffect(() => {
    if (!webapp) return;
    let cancelled = false;
    setPage({ status: "loading" });
    const request = loadPage
      ? loadPage(path)
      : fetchFilePreview(tokenRef.current, sessionKey, path, "", "page");
    request
      .then((payload) => {
        if (cancelled) return;
        if (payload.kind !== "page" || typeof payload.html !== "string") {
          setPage({ status: "error" });
          return;
        }
        setPage({ status: "ready", payload });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setPage({
            status: "error",
            ...(error instanceof ApiError ? { message: error.message } : {}),
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [loadPage, path, sessionKey, webapp]);

  const reportImageError = useCallback(() => setState({ status: "error" }), []);
  return <FilePreviewPanelView key={`${sessionKey}:${path}`} path={path} state={state}
    page={webapp ? page : undefined}
    imageOpen={imageOpen}
    onOpenFilePreview={onOpenFilePreview}
    onImageOpenChange={setImageOpen} onImageError={reportImageError} />;
}
