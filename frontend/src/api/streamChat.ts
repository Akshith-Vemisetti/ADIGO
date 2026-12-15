import { authenticatedFetch, parseErrorResponse } from '@/api/client';
import type {
  CitationItem,
  StreamDonePayload,
  StreamErrorPayload,
  StreamSourcePreview,
  StreamStatusPayload,
} from '@/types/chat';

export interface StreamChatHandlers {
  onStatus?: (payload: StreamStatusPayload) => void;
  onSources?: (sources: StreamSourcePreview[]) => void;
  onToken?: (delta: string) => void;
  onCitations?: (citations: CitationItem[]) => void;
  onDone?: (payload: StreamDonePayload) => void;
  onError?: (payload: StreamErrorPayload) => void;
}

export interface StreamChatParams {
  conversationId: string;
  content: string;
  clientMessageId: string;
  signal: AbortSignal;
  handlers: StreamChatHandlers;
}

function dispatchSseFrame(rawFrame: string, handlers: StreamChatHandlers): void {
  const lines = rawFrame.split(/\r?\n/);
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(':')) {
      continue;
    }
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (dataLines.length === 0) {
    return;
  }

  const parsed = JSON.parse(dataLines.join('\n')) as unknown;
  switch (eventName) {
    case 'status':
      handlers.onStatus?.(parsed as StreamStatusPayload);
      break;
    case 'sources': {
      const payload = parsed as { sources?: StreamSourcePreview[] };
      handlers.onSources?.(payload.sources ?? []);
      break;
    }
    case 'token': {
      const payload = parsed as { content?: string };
      if (typeof payload.content === 'string' && payload.content) {
        handlers.onToken?.(payload.content);
      }
      break;
    }
    case 'citations': {
      const payload = parsed as { citations?: CitationItem[] };
      handlers.onCitations?.(payload.citations ?? []);
      break;
    }
    case 'done':
      handlers.onDone?.(parsed as StreamDonePayload);
      break;
    case 'error':
      handlers.onError?.(parsed as StreamErrorPayload);
      break;
    default:
      break;
  }
}

export async function streamChatMessage({
  conversationId,
  content,
  clientMessageId,
  signal,
  handlers,
}: StreamChatParams): Promise<void> {
  const response = await authenticatedFetch(
    `/conversations/${encodeURIComponent(conversationId)}/messages/stream`,
    {
      method: 'POST',
      headers: {
        Accept: 'text/event-stream',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        content,
        client_message_id: clientMessageId,
      }),
      signal,
    },
  );

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  if (!response.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const readWithAbort = async (): Promise<ReadableStreamReadResult<Uint8Array>> => {
    if (signal.aborted) {
      return { value: undefined, done: true };
    }
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        resolve({ value: undefined, done: true });
      };
      signal.addEventListener('abort', onAbort, { once: true });
      reader.read().then(
        (result) => {
          signal.removeEventListener('abort', onAbort);
          resolve(result);
        },
        (err: unknown) => {
          signal.removeEventListener('abort', onAbort);
          reject(err instanceof Error ? err : new Error(String(err)));
        },
      );
    });
  };

  try {
    while (!signal.aborted) {
      const { value, done } = await readWithAbort();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });

      let delimiterIdx = buffer.search(/\r?\n\r?\n/);
      while (delimiterIdx !== -1) {
        const frame = buffer.slice(0, delimiterIdx);
        const skipLen = buffer.slice(delimiterIdx).startsWith('\r\n\r\n') ? 4 : 2;
        buffer = buffer.slice(delimiterIdx + skipLen);
        if (frame.trim()) {
          dispatchSseFrame(frame, handlers);
        }
        delimiterIdx = buffer.search(/\r?\n\r?\n/);
      }
    }

    const trailing = decoder.decode();
    if (trailing) {
      buffer += trailing;
    }
    if (buffer.trim() && !signal.aborted) {
      dispatchSseFrame(buffer, handlers);
    }
  } finally {
    void reader.cancel().catch(() => undefined);
  }
}
