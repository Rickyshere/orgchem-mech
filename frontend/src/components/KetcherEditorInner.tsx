import { useMemo, useRef } from "react";
import { Editor } from "ketcher-react";
import { StandaloneStructServiceProvider } from "ketcher-standalone";
import "ketcher-react/dist/index.css";

interface KetcherEditorInnerProps {
  initialSmiles?: string;
  onReady: (api: { getSmiles: () => Promise<string>; setMolecule: (s: string) => Promise<void> }) => void;
}

export default function KetcherEditorInner({ initialSmiles, onReady }: KetcherEditorInnerProps) {
  const provider = useMemo(() => new StandaloneStructServiceProvider(), []);
  const initializedRef = useRef(false);

  return (
    <div className="h-full w-full">
      <Editor
        staticResourcesUrl=""
        structServiceProvider={provider}
        errorHandler={(message: string) => {
          console.warn("Ketcher notice:", message);
        }}
        onInit={(ketcher) => {
          if (initializedRef.current) return;
          initializedRef.current = true;
          onReady({
            getSmiles: () => ketcher.getSmiles(),
            setMolecule: (s: string) => ketcher.setMolecule(s),
          });
          if (initialSmiles && initialSmiles.trim()) {
            ketcher.setMolecule(initialSmiles.trim()).catch(() => {});
          }
        }}
      />
    </div>
  );
}
