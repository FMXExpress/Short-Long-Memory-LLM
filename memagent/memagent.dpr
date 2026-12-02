program memagent;

(* memagent for Delphi: the same program as memagent.lpr (Free Pascal), both running
   Mem.Main. Delphi 10.4 or newer; Win64 is the target the units are written for, and
   Linux64 / macOS take the POSIX branches. At run time it needs what a Free Pascal
   build needs: llama.cpp's libraries ([llama] lib_dir), sqlite3.dll next to the
   executable on Windows, and ONNX Runtime for retrieval (memagent --provision). *)

{$APPTYPE CONSOLE}

{$I memagent.inc}

uses
  Mem.Utf8 in 'Mem.Utf8.pas',
  Mem.Main in 'Mem.Main.pas',
  Mem.Agent in 'Mem.Agent.pas',
  Mem.Body in 'Mem.Body.pas',
  Mem.Compat in 'Mem.Compat.pas',
  Mem.Config in 'Mem.Config.pas',
  Mem.Consolidate in 'Mem.Consolidate.pas',
  Mem.Dates in 'Mem.Dates.pas',
  Mem.Db in 'Mem.Db.pas',
  Mem.Decide in 'Mem.Decide.pas',
  Mem.Download in 'Mem.Download.pas',
  Mem.DynLib in 'Mem.DynLib.pas',
  Mem.Embed.Models in 'Mem.Embed.Models.pas',
  Mem.Embed.Onnx in 'Mem.Embed.Onnx.pas',
  Mem.Embed.Static in 'Mem.Embed.Static.pas',
  Mem.Engine in 'Mem.Engine.pas',
  Mem.Engine.Llama in 'Mem.Engine.Llama.pas',
  Mem.Examples in 'Mem.Examples.pas',
  Mem.Extract in 'Mem.Extract.pas',
  Mem.Gguf in 'Mem.Gguf.pas',
  Mem.Guard in 'Mem.Guard.pas',
  Mem.Https in 'Mem.Https.pas',
  Mem.Import in 'Mem.Import.pas',
  Mem.Json in 'Mem.Json.pas',
  Mem.Layout in 'Mem.Layout.pas',
  Mem.Llama in 'Mem.Llama.pas',
  Mem.LlamaChat in 'Mem.LlamaChat.pas',
  Mem.Onnx in 'Mem.Onnx.pas',
  Mem.Onnx.Api in 'Mem.Onnx.Api.pas',
  Mem.Onnx.Posix in 'Mem.Onnx.Posix.pas',
  Mem.Onnx.Provision in 'Mem.Onnx.Provision.pas',
  Mem.Onnx.Runtime in 'Mem.Onnx.Runtime.pas',
  Mem.Priors in 'Mem.Priors.pas',
  Mem.Process in 'Mem.Process.pas',
  Mem.Recall in 'Mem.Recall.pas',
  Mem.Regex in 'Mem.Regex.pas',
  Mem.Rerank.Onnx in 'Mem.Rerank.Onnx.pas',
  Mem.Retrieval in 'Mem.Retrieval.pas',
  Mem.SentencePiece in 'Mem.SentencePiece.pas',
  Mem.Setup in 'Mem.Setup.pas',
  Mem.Store in 'Mem.Store.pas',
  Mem.Text in 'Mem.Text.pas',
  Mem.Tokenizer in 'Mem.Tokenizer.pas',
  Mem.Train in 'Mem.Train.pas';

begin
  Run;
end.
