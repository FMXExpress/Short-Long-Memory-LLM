unit Mem.Compat;

(* The few Free Pascal RTL names memagent uses that Delphi's RTL lacks, defined for
   Delphi under the same names so the calling code reads the same for both compilers.
   Under Free Pascal this unit is empty, the RTL's own versions being used, except
   for TStringArray under -Mdelphiunicode (FPC's is an array of AnsiString). *)

{$I memagent.inc}

interface

{$IF DEFINED(FPC) AND DEFINED(UNICODE)}
type
  TStringArray = array of string;
{$IFEND}

{$IFNDEF FPC}

uses
  System.SysUtils, System.Classes, System.SyncObjs;

type
  TStringArray = TArray<string>;
  { FPC's critical-section procedures, on a TCriticalSection }
  TRTLCriticalSection = TCriticalSection;

procedure InitCriticalSection(var ACs: TRTLCriticalSection);
procedure DoneCriticalSection(var ACs: TRTLCriticalSection);
procedure EnterCriticalSection(var ACs: TRTLCriticalSection);
procedure LeaveCriticalSection(var ACs: TRTLCriticalSection);

{ the temporary directory, with a trailing separator }
function GetTempDir: string;
function GetProcessID: Cardinal;
{ the number of words in S, words being separated by any of ADelims }
function WordCount(const S: string; const ADelims: TSysCharSet): Integer;
{ word AIndex (1-based) of S, or '' }
function ExtractWord(AIndex: Integer; const S: string; const ADelims: TSysCharSet): string;
function GetEnvironmentVariableCount: Integer;
{ entry AIndex (1-based), as NAME=value }
function GetEnvironmentString(AIndex: Integer): string;
{ AName found in one of the ADirs (separated by PathSep), or '' (FPC's SysUtils.ExeSearch) }
function ExeSearch(const AName: string; const ADirs: string = ''): string;
{ the position of the last ASub in S, or 0 (FPC's StrUtils.RPos) }
function RPos(const ASub, S: string): Integer;
{ the old value of ATarget, as FPC returns it }
function InterLockedExchangeAdd(var ATarget: Integer; AValue: Integer): Integer;
function InterLockedExchange(var ATarget: Integer; AValue: Integer): Integer;

{$ENDIF}

implementation

{$IFNDEF FPC}

uses
  {$IFDEF MSWINDOWS}Winapi.Windows,{$ENDIF}
  {$IFDEF POSIX}Posix.Unistd,{$ENDIF}
  System.IOUtils;

{$IFDEF POSIX}
var
  environ: PPAnsiChar; external 'libc.so.6' name 'environ';
{$ENDIF}

var
  GEnv: TStringList;

procedure LoadEnv;
{$IFDEF MSWINDOWS}
var
  P, LBlock: PChar;
{$ENDIF}
{$IFDEF POSIX}
var
  P: PPAnsiChar;
{$ENDIF}
begin
  if GEnv <> nil then
    Exit;
  GEnv := TStringList.Create;
  {$IFDEF MSWINDOWS}
  LBlock := GetEnvironmentStrings;
  try
    P := LBlock;
    while P^ <> #0 do
    begin
      if P^ <> '=' then   { the per-drive "=C:=C:\..." entries }
        GEnv.Add(P);
      Inc(P, StrLen(P) + 1);
    end;
  finally
    FreeEnvironmentStrings(LBlock);
  end;
  {$ENDIF}
  {$IFDEF POSIX}
  P := environ;
  while (P <> nil) and (P^ <> nil) do
  begin
    GEnv.Add(UTF8ToString(P^));
    Inc(P);
  end;
  {$ENDIF}
end;

function GetEnvironmentVariableCount: Integer;
begin
  LoadEnv;
  Result := GEnv.Count;
end;

function GetEnvironmentString(AIndex: Integer): string;
begin
  LoadEnv;
  if (AIndex >= 1) and (AIndex <= GEnv.Count) then
    Result := GEnv[AIndex - 1]
  else
    Result := '';
end;

function GetTempDir: string;
begin
  Result := IncludeTrailingPathDelimiter(TPath.GetTempPath);
end;

function GetProcessID: Cardinal;
begin
  {$IFDEF MSWINDOWS}
  Result := GetCurrentProcessId;
  {$ELSE}
  Result := Cardinal(getpid);
  {$ENDIF}
end;

function WordCount(const S: string; const ADelims: TSysCharSet): Integer;
var
  I: Integer;
  LIn: Boolean;
begin
  Result := 0;
  LIn := False;
  for I := 1 to Length(S) do
    if CharInSet(S[I], ADelims) then
      LIn := False
    else if not LIn then
    begin
      LIn := True;
      Inc(Result);
    end;
end;

function ExtractWord(AIndex: Integer; const S: string; const ADelims: TSysCharSet): string;
var
  I, N, LStart: Integer;
begin
  Result := '';
  N := 0;
  I := 1;
  while I <= Length(S) do
  begin
    while (I <= Length(S)) and CharInSet(S[I], ADelims) do
      Inc(I);
    if I > Length(S) then
      Break;
    LStart := I;
    while (I <= Length(S)) and not CharInSet(S[I], ADelims) do
      Inc(I);
    Inc(N);
    if N = AIndex then
      Exit(Copy(S, LStart, I - LStart));
  end;
end;

function ExeSearch(const AName: string; const ADirs: string): string;
var
  LDirs: TArray<string>;
  D: string;
begin
  if FileExists(AName) then
    Exit(ExpandFileName(AName));
  LDirs := ADirs.Split([PathSep]);
  for D in LDirs do
    if (D <> '') and FileExists(IncludeTrailingPathDelimiter(D) + AName) then
      Exit(IncludeTrailingPathDelimiter(D) + AName);
  Result := '';
end;

function RPos(const ASub, S: string): Integer;
var
  I: Integer;
begin
  for I := Length(S) - Length(ASub) + 1 downto 1 do
    if (ASub <> '') and (Copy(S, I, Length(ASub)) = ASub) then
      Exit(I);
  Result := 0;
end;

procedure InitCriticalSection(var ACs: TRTLCriticalSection);
begin
  ACs := TCriticalSection.Create;
end;

procedure DoneCriticalSection(var ACs: TRTLCriticalSection);
begin
  FreeAndNil(ACs);
end;

procedure EnterCriticalSection(var ACs: TRTLCriticalSection);
begin
  ACs.Enter;
end;

procedure LeaveCriticalSection(var ACs: TRTLCriticalSection);
begin
  ACs.Leave;
end;

function InterLockedExchangeAdd(var ATarget: Integer; AValue: Integer): Integer;
begin
  Result := TInterlocked.Add(ATarget, AValue) - AValue;
end;

function InterLockedExchange(var ATarget: Integer; AValue: Integer): Integer;
begin
  Result := TInterlocked.Exchange(ATarget, AValue);
end;

initialization

finalization
  GEnv.Free;

{$ENDIF}

end.
