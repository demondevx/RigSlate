import { QueryClient, QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { createEventsSocket } from "./api/ws";
import { StudioShell } from "./components/layout/StudioShell";
import { useStudioStore } from "./stores/studioStore";
import type { WsEventEnvelope } from "./types/api";

export interface AppProps {
  queryClient?: QueryClient;
}

function createDefaultQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: 1,
        refetchOnWindowFocus: false,
        staleTime: 10_000,
      },
    },
  });
}

function StudioEventsBridge() {
  const queryClient = useQueryClient();

  useEffect(() => {
    const handleEvent = (event: WsEventEnvelope) => {
      useStudioStore.getState().handleWsEvent(event);

      if (event.type === "job.state_changed") {
        void queryClient.invalidateQueries({ queryKey: ["queue"] });
        void queryClient.invalidateQueries({ queryKey: ["takes"] });
        void queryClient.invalidateQueries({ queryKey: ["shots"] });
        void queryClient.invalidateQueries({ queryKey: ["timeline"] });
        void queryClient.invalidateQueries({ queryKey: ["assets"] });
        void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      } else if (event.type === "shot.created") {
        void queryClient.invalidateQueries({ queryKey: ["shots"] });
        void queryClient.invalidateQueries({ queryKey: ["timeline"] });
        void queryClient.invalidateQueries({ queryKey: ["assets"] });
        void queryClient.invalidateQueries({ queryKey: ["queue"] });
      }
    };

    const disconnect = createEventsSocket(handleEvent, (connected) => {
      useStudioStore.getState().setWsConnected(connected);
    });

    return () => {
      disconnect();
    };
  }, [queryClient]);

  return null;
}

export function App({ queryClient: externalQueryClient }: AppProps) {
  const [defaultQueryClient] = useState<QueryClient>(() => createDefaultQueryClient());
  const activeQueryClient = externalQueryClient ?? defaultQueryClient;

  return (
    <QueryClientProvider client={activeQueryClient}>
      <StudioEventsBridge />
      <StudioShell />
    </QueryClientProvider>
  );
}

export default App;
