program memagent;

(* memagent: a Free Pascal agent with two-tier memory.
   Short-term: the chat context plus FTS5 RAG over messages and facts.
   Long-term:  facts baked into a LoRA by a background trainer on a second
               GPU and hot-swapped into the running model.

   The Free Pascal program; memagent.dpr is the same for Delphi. The work is in
   Mem.Main. *)

{$I memagent.inc}

uses
  {$IFDEF UNIX}cthreads, cwstring,{$ENDIF}
  Mem.Utf8, Mem.Main;

begin
  Run;
end.
