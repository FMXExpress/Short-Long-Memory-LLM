unit Mem.Text;

(* Text at the edges of the program, where strings become bytes: pipes, files and C
   calls all carry UTF-8.

   Under Free Pascal (Delphi mode) a string already holds UTF-8 bytes, so these are
   plain copies. Under Delphi, and under Free Pascal built with -Mdelphiunicode, a
   string is UTF-16 and these encode and decode. Code that goes through them reads the
   same for both. *)

{$I memagent.inc}

interface

uses
  SysUtils, Classes, Mem.Compat;

{ S as UTF-8 bytes, ready for PAnsiChar(...) or a stream }
function ToUtf8(const S: string): UTF8String;
{ ALen UTF-8 bytes at P (ALen < 0: up to the terminating #0) as a string }
function FromUtf8(P: PAnsiChar; ALen: Integer = -1): string; overload;
function FromUtf8(const AUtf8: RawByteString): string; overload;
function FromUtf8Bytes(const ABytes: TBytes): string;

{ the bytes before the terminating #0 (SysUtils.StrLen on PAnsiChar is deprecated in Delphi) }
function CStrLen(P: PAnsiChar): Integer;

{ writes S to AStream as UTF-8 }
procedure WriteUtf8(AStream: TStream; const S: string);
{ the whole file as text, UTF-8 (a byte order mark is skipped) }
function ReadFileText(const APath: string): string;
{ writes the file as UTF-8, without a byte order mark }
procedure WriteFileText(const APath, AText: string);
{ TStrings.LoadFromFile / SaveToFile as UTF-8 without a byte order mark: Delphi
  otherwise reads a file without one in the ANSI codepage }
procedure LoadLines(AList: TStrings; const APath: string);
procedure SaveLines(AList: TStrings; const APath: string);

(* C in ASet, the same under both string models. Under UTF-8 strings it is just that;
   under UTF-16 an ASCII character is looked up as is, and any other one is in ASet
   when ASet holds the non-ASCII range #128..#255, as its UTF-8 bytes would be (a bare
   "in" would turn "é" into "?" under FPC, or test only its low byte under Delphi). *)
function CharIn(C: Char; const ASet: TSysCharSet): Boolean; inline;

{ the index of S in AValues, or -1 (case-sensitive unless AIgnoreCase); the same
  under both string models, where StrUtils' IndexStr takes AnsiStrings under FPC }
function StrIndex(const S: string; const AValues: array of string; AIgnoreCase: Boolean = False): Integer;

{ S cut at each ADelim (Delphi's SplitString, the same under both string models) }
function SplitText(const S: string; ADelim: Char): TStringArray;
{ the lines of AList as an array }
function LinesOf(AList: TStrings): TStringArray;

type
  (* Lines from a stream of UTF-8 bytes (a child's stdout): bytes are kept until a
     whole line has come, so a character split across two reads is never cut. *)
  TUtf8LineBuffer = class
  private
    FBuf: TBytes;
    FLen: Integer;
  public
    { adds ACount bytes read from a pipe }
    procedure Append(const ABuf; ACount: Integer);
    { the next whole line (without its #10), or False when there is none yet }
    function NextLine(out ALine: string): Boolean;
    { everything buffered, as text, and empties the buffer }
    function TakeAll: string;
    function Empty: Boolean;
  end;

implementation

function CStrLen(P: PAnsiChar): Integer;
begin
  Result := 0;
  if P <> nil then
    while P[Result] <> #0 do
      Inc(Result);
end;

function ToUtf8(const S: string): UTF8String;
begin
  {$IFDEF UNICODE}
  Result := UTF8Encode(S);
  {$ELSE}
  SetLength(Result, Length(S));
  if S <> '' then
    Move(S[1], Result[1], Length(S));
  {$ENDIF}
end;

function FromUtf8(P: PAnsiChar; ALen: Integer): string;
var
  LRaw: RawByteString;
begin
  if P = nil then
    Exit('');
  if ALen < 0 then
    ALen := CStrLen(P);
  {$IFDEF UNICODE}
  SetLength(LRaw, ALen);
  if ALen > 0 then
    Move(P^, LRaw[1], ALen);
  {$IFDEF FPC}
  Result := UTF8Decode(LRaw);
  {$ELSE}
  Result := UTF8ToString(LRaw);
  {$ENDIF}
  {$ELSE}
  SetLength(Result, ALen);
  if ALen > 0 then
    Move(P^, Result[1], ALen);
  LRaw := '';
  {$ENDIF}
end;

function FromUtf8(const AUtf8: RawByteString): string;
begin
  if AUtf8 = '' then
    Exit('');
  Result := FromUtf8(PAnsiChar(Pointer(AUtf8)), Length(AUtf8));
end;

function FromUtf8Bytes(const ABytes: TBytes): string;
begin
  if Length(ABytes) = 0 then
    Exit('');
  Result := FromUtf8(PAnsiChar(@ABytes[0]), Length(ABytes));
end;

procedure WriteUtf8(AStream: TStream; const S: string);
var
  LUtf8: UTF8String;
begin
  LUtf8 := ToUtf8(S);
  if LUtf8 <> '' then
    AStream.WriteBuffer(LUtf8[1], Length(LUtf8));
end;

function ReadFileText(const APath: string): string;
var
  F: TFileStream;
  LBytes: TBytes;
  N, LLen, LSkip: Integer;
begin
  { read to the end rather than trusting Size: /proc and /sys files report 0 }
  F := TFileStream.Create(APath, fmOpenRead or fmShareDenyNone);
  try
    SetLength(LBytes, F.Size + 4096);
    LLen := 0;
    repeat
      if LLen = Length(LBytes) then
        SetLength(LBytes, 2 * Length(LBytes));
      N := F.Read(LBytes[LLen], Length(LBytes) - LLen);
      if N > 0 then
        Inc(LLen, N);
    until N <= 0;
  finally
    F.Free;
  end;
  LSkip := 0;
  if (LLen >= 3) and (LBytes[0] = $EF) and (LBytes[1] = $BB) and (LBytes[2] = $BF) then
    LSkip := 3;
  if LLen = LSkip then
    Exit('');
  Result := FromUtf8(PAnsiChar(@LBytes[LSkip]), LLen - LSkip);
end;

procedure WriteFileText(const APath, AText: string);
var
  F: TFileStream;
begin
  F := TFileStream.Create(APath, fmCreate);
  try
    WriteUtf8(F, AText);
  finally
    F.Free;
  end;
end;

procedure LoadLines(AList: TStrings; const APath: string);
begin
  AList.Text := ReadFileText(APath);
end;

procedure SaveLines(AList: TStrings; const APath: string);
begin
  WriteFileText(APath, AList.Text);
end;

function CharIn(C: Char; const ASet: TSysCharSet): Boolean;
begin
  {$IFDEF UNICODE}
  if Ord(C) < 128 then
    Result := AnsiChar(Ord(C)) in ASet
  else
    Result := AnsiChar(#128) in ASet;
  {$ELSE}
  Result := C in ASet;
  {$ENDIF}
end;

function StrIndex(const S: string; const AValues: array of string; AIgnoreCase: Boolean): Integer;
begin
  for Result := 0 to High(AValues) do
    if (AValues[Result] = S) or AIgnoreCase and SameText(AValues[Result], S) then
      Exit;
  Result := -1;
end;

function SplitText(const S: string; ADelim: Char): TStringArray;
var
  I, LStart, N: Integer;
begin
  Result := nil;
  N := 0;
  LStart := 1;
  for I := 1 to Length(S) + 1 do
    if (I > Length(S)) or (S[I] = ADelim) then
    begin
      SetLength(Result, N + 1);
      Result[N] := Copy(S, LStart, I - LStart);
      Inc(N);
      LStart := I + 1;
    end;
end;

function LinesOf(AList: TStrings): TStringArray;
var
  I: Integer;
begin
  SetLength(Result, AList.Count);
  for I := 0 to AList.Count - 1 do
    Result[I] := AList[I];
end;

{ TUtf8LineBuffer }

procedure TUtf8LineBuffer.Append(const ABuf; ACount: Integer);
begin
  if ACount <= 0 then
    Exit;
  if FLen + ACount > Length(FBuf) then
    SetLength(FBuf, 2 * (FLen + ACount));
  Move(ABuf, FBuf[FLen], ACount);
  Inc(FLen, ACount);
end;

function TUtf8LineBuffer.NextLine(out ALine: string): Boolean;
var
  P: Integer;
begin
  P := 0;
  while (P < FLen) and (FBuf[P] <> 10) do
    Inc(P);
  Result := P < FLen;
  if not Result then
  begin
    ALine := '';
    Exit;
  end;
  if P > 0 then
    ALine := FromUtf8(PAnsiChar(@FBuf[0]), P)
  else
    ALine := '';
  Dec(FLen, P + 1);
  if FLen > 0 then
    Move(FBuf[P + 1], FBuf[0], FLen);
end;

function TUtf8LineBuffer.TakeAll: string;
begin
  if FLen > 0 then
    Result := FromUtf8(PAnsiChar(@FBuf[0]), FLen)
  else
    Result := '';
  FLen := 0;
end;

function TUtf8LineBuffer.Empty: Boolean;
begin
  Result := FLen = 0;
end;

end.
