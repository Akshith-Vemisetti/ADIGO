import { describe, expect, it } from 'vitest';

import {
  citationListSchema,
  conversationListResponseSchema,
  envConfigSchema,
  messageListResponseSchema,
  questionInputSchema,
  selectedDocumentIdsSchema,
} from '@/schemas/bounded';

describe('Zod 4 bounded schemas', () => {
  it('accepts valid environment config and rejects empty or oversized URLs', () => {
    expect(envConfigSchema.parse({ apiBaseUrl: 'https://adigo.example.com/api/v1' })).toEqual({
      apiBaseUrl: 'https://adigo.example.com/api/v1',
    });
    expect(envConfigSchema.safeParse({ apiBaseUrl: '' }).success).toBe(false);
    expect(envConfigSchema.safeParse({ apiBaseUrl: 'a'.repeat(513) }).success).toBe(false);
  });

  it('rejects oversized constrained arrays for selected documents, citations, conversations, and messages', () => {
    const tooManyDocs = Array.from({ length: 201 }, (_, i) => `doc-${String(i)}`);
    expect(selectedDocumentIdsSchema.safeParse(tooManyDocs).success).toBe(false);
    expect(selectedDocumentIdsSchema.safeParse(['doc-1', 'doc-2']).success).toBe(true);

    const tooManyCitations = Array.from({ length: 65 }, (_, i) => ({
      citation_id: (i % 64) + 1,
      document_id: `doc-${String(i)}`,
      document_name: 'paper.pdf',
    }));
    expect(citationListSchema.safeParse(tooManyCitations).success).toBe(false);

    const tooManyConversations = Array.from({ length: 101 }, (_, i) => ({
      id: `conv-${String(i)}`,
      collection_id: 'col-1',
      title: 'Test',
      provider: 'groq' as const,
      model: 'openai/gpt-oss-120b',
      selected_document_ids: [],
    }));
    expect(conversationListResponseSchema.safeParse({ items: tooManyConversations }).success).toBe(
      false,
    );

    const tooManyMessages = Array.from({ length: 101 }, (_, i) => ({
      id: `msg-${String(i)}`,
      role: 'assistant' as const,
      content: 'Pune [1].',
      citations: [],
    }));
    expect(messageListResponseSchema.safeParse({ items: tooManyMessages }).success).toBe(false);
  });

  it('validates valid API responses and bounded question inputs', () => {
    const validConvList = {
      items: [
        {
          id: 'conv-1',
          collection_id: 'col-1',
          title: 'Project Iris',
          provider: 'gemini' as const,
          model: 'gemini-3.5-flash-lite',
          selected_document_ids: ['doc-1'],
        },
      ],
    };
    expect(conversationListResponseSchema.parse(validConvList)).toEqual(validConvList);

    expect(questionInputSchema.safeParse('Where is Project Iris?').success).toBe(true);
    expect(questionInputSchema.safeParse('   ').success).toBe(false);
    expect(questionInputSchema.safeParse('x'.repeat(4001)).success).toBe(false);
  });
});
