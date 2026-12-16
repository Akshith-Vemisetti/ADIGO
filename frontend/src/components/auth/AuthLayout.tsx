import { Moon, Sun } from 'lucide-react';
import type { ReactNode } from 'react';

import { Button } from '@/components/ui/button';
import { useTheme } from '@/hooks/useTheme';

function DocumentIllustration() {
  return (
    <div
      aria-hidden="true"
      className="relative mx-auto aspect-[1.15] w-full max-w-[34rem] overflow-hidden rounded-[2rem] border border-[#aaa891]/70 bg-[#e8e7d8] p-8 shadow-[0_24px_70px_rgb(35_39_32_/_10%)] dark:border-[#52584c] dark:bg-[#30372f] sm:aspect-[1.35]"
    >
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_55%_48%,#f8f6e8_0%,#e7e6d7_72%)] dark:bg-[radial-gradient(ellipse_at_55%_48%,#3b4338_0%,#282e26_72%)]" />
      <div className="absolute left-[22%] top-[15%] h-[72%] w-[53%] rotate-[-8deg] rounded-sm border border-[#c7c5b3] bg-[#d6dfcd] shadow-lg dark:border-[#596a53] dark:bg-[#42513f]" />
      <div className="absolute left-[27%] top-[12%] flex h-[75%] w-[53%] rotate-[4deg] flex-col gap-3 rounded-sm border border-[#cbc7b9] bg-[#fbf8ed] p-5 shadow-xl sm:p-7">
        <div className="h-2 w-1/3 rounded-full bg-[#385842]/55" />
        <div className="h-2 w-3/4 rounded-full bg-[#aeb3a4]" />
        <div className="h-2 w-full rounded-full bg-[#c4c6b8]" />
        <div className="h-2 w-5/6 rounded-full bg-[#c4c6b8]" />
        <div className="mt-1 h-16 w-2/3 rounded-sm bg-[#dce4d6] sm:h-20" />
        <div className="h-2 w-full rounded-full bg-[#c4c6b8]" />
        <div className="h-2 w-4/5 rounded-full bg-[#c4c6b8]" />
        <div className="h-3 w-3/4 rounded-sm bg-[#eadb9d]" />
        <div className="h-2 w-full rounded-full bg-[#c4c6b8]" />
        <div className="h-3 w-1/2 rounded-sm bg-[#b8cba9]" />
        <div className="mt-auto h-10 w-3/4 border border-dashed border-[#8c927d] bg-[#f2efe3]" />
      </div>
      <div className="absolute left-[7%] top-[22%] rounded-md border border-[#244a39] bg-[#f6f2e9] px-3 py-1.5 font-serif text-xs text-[#232720] shadow-sm sm:text-sm">
        Document
      </div>
      <div className="absolute right-[5%] top-[42%] rounded-md border border-[#244a39] bg-[#f6f2e9] px-3 py-1.5 font-serif text-xs text-[#232720] shadow-sm sm:text-sm">
        Annotation
      </div>
      <div className="absolute right-[5%] top-[69%] rounded-md border border-[#244a39] bg-[#f6f2e9] px-3 py-1.5 font-serif text-xs text-[#232720] shadow-sm sm:text-sm">
        Key point
      </div>
      <div className="absolute left-[13%] bottom-[8%] rounded-md border border-[#244a39] bg-[#f6f2e9] px-3 py-1.5 font-serif text-xs text-[#232720] shadow-sm sm:text-sm">
        Source excerpt
      </div>
      <div className="absolute left-[18%] top-[30%] h-2.5 w-2.5 rounded-full bg-[#244a39]" />
      <div className="absolute right-[26%] top-[48%] h-2.5 w-2.5 rounded-full bg-[#244a39]" />
      <div className="absolute right-[26%] top-[73%] h-2.5 w-2.5 rounded-full bg-[#244a39]" />
    </div>
  );
}

export function AuthLayout({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useTheme();

  return (
    <main className="relative grid min-h-[100dvh] grid-cols-1 bg-background lg:grid-cols-2">
      <div className="absolute right-4 top-4 z-10 sm:right-6 sm:top-6">
        <Button
          variant="outline"
          size="icon"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>
      </div>

      <section className="order-1 flex min-h-[100dvh] items-center justify-center px-5 py-16 sm:px-8 lg:order-2 lg:px-12">
        <div className="w-full max-w-md">{children}</div>
      </section>

      <section className="order-2 hidden items-center justify-center border-t border-border bg-[#eeeadf] px-8 py-12 dark:bg-[#282e26] lg:order-1 lg:flex lg:min-h-[100dvh] lg:border-r lg:border-t-0 lg:px-12">
        <div className="w-full max-w-xl">
          <div className="mb-9 max-w-md">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-primary">
              Research, with sources
            </p>
            <h2 className="mt-3 text-3xl leading-tight text-[#232720] dark:text-foreground xl:text-4xl">
              Your documents, ready for closer reading.
            </h2>
            <p className="mt-3 text-sm leading-6 text-[#62685e] dark:text-muted-foreground">
              Bring your own material together and follow every answer back to its supporting
              excerpt.
            </p>
          </div>
          <DocumentIllustration />
          <p className="mt-6 text-center text-xs text-[#62685e] dark:text-muted-foreground">
            Private collections · Clear citations · Focused research
          </p>
        </div>
      </section>

      <div className="order-3 border-t border-border bg-[#eeeadf] px-5 py-6 dark:bg-[#282e26] lg:hidden">
        <div className="mx-auto max-w-sm">
          <p className="mb-4 text-center font-serif text-sm text-muted-foreground">
            Keep your sources close as you work.
          </p>
          <DocumentIllustration />
        </div>
      </div>
    </main>
  );
}
