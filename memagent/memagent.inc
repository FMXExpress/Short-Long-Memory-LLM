(* Compiler settings shared by every memagent unit and program, for Free Pascal and
   Delphi alike.

   Free Pascal compiles in Delphi mode. Built with -Mdelphiunicode it keeps that mode
   instead, so string is UnicodeString and Char is WideChar, the way they are under
   Delphi: make test-unicode runs the tests that way, which checks the code that
   moves text between strings and bytes (pipes, files, C calls) without Delphi. *)

{$IFDEF FPC}
  {$IFNDEF UNICODE}
    {$MODE DELPHI}
  {$ENDIF}
{$ELSE}
  { typed pointers index like arrays (the logits a PSingle points at), as in FPC }
  {$POINTERMATH ON}
{$ENDIF}
{$H+}
