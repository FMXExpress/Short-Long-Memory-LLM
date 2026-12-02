unit Mem.DynLib;

(* Loading a native library at run time, the same calls for Free Pascal (dynlibs) and
   Delphi (LoadLibrary / dlopen), and the C integer types the bindings use. *)

{$I memagent.inc}

interface

uses
  SysUtils
  {$IFDEF FPC}, dynlibs{$ENDIF}
  {$IF NOT DEFINED(FPC) AND DEFINED(MSWINDOWS)}, Winapi.Windows{$IFEND};

type
  {$IFDEF FPC}
  TLibHandle = dynlibs.TLibHandle;
  {$ELSE}
  TLibHandle = HMODULE;
  {$ENDIF}

  cint = Int32;
  cuint = UInt32;
  csize_t = NativeUInt;
  {$IF DEFINED(MSWINDOWS)}
  clong = Int32;
  culong = UInt32;
  {$ELSE}
  clong = NativeInt;
  culong = NativeUInt;
  {$IFEND}

const
  NilLib = TLibHandle(0);

{ NilLib when the library cannot be loaded; LibError then says why }
function LibLoad(const APath: string): TLibHandle;
{ nil when the library has no such symbol }
function LibSymbol(ALib: TLibHandle; const AName: string): Pointer;
procedure LibFree(ALib: TLibHandle);
function LibError: string;

implementation

{$IF NOT DEFINED(FPC) AND DEFINED(POSIX)}
uses
  Posix.Dlfcn;
{$IFEND}

{$IF NOT DEFINED(FPC) AND DEFINED(MSWINDOWS)}
var
  GLastError: Cardinal;
{$IFEND}

function LibLoad(const APath: string): TLibHandle;
begin
  {$IFDEF FPC}
  Result := LoadLibrary(APath);
  {$ELSE}
  {$IFDEF MSWINDOWS}
  Result := Winapi.Windows.LoadLibrary(PChar(APath));
  if Result = 0 then
    GLastError := GetLastError;
  {$ELSE}
  Result := TLibHandle(dlopen(PAnsiChar(UTF8String(APath)), RTLD_NOW or RTLD_GLOBAL));
  {$ENDIF}
  {$ENDIF}
end;

function LibSymbol(ALib: TLibHandle; const AName: string): Pointer;
begin
  if ALib = NilLib then
    Exit(nil);
  {$IFDEF FPC}
  Result := GetProcedureAddress(ALib, AnsiString(AName));
  {$ELSE}
  {$IFDEF MSWINDOWS}
  Result := Winapi.Windows.GetProcAddress(ALib, PChar(AName));
  {$ELSE}
  Result := dlsym(NativeUInt(ALib), PAnsiChar(UTF8String(AName)));
  {$ENDIF}
  {$ENDIF}
end;

procedure LibFree(ALib: TLibHandle);
begin
  if ALib = NilLib then
    Exit;
  {$IFDEF FPC}
  UnloadLibrary(ALib);
  {$ELSE}
  {$IFDEF MSWINDOWS}
  Winapi.Windows.FreeLibrary(ALib);
  {$ELSE}
  dlclose(NativeUInt(ALib));
  {$ENDIF}
  {$ENDIF}
end;

function LibError: string;
begin
  {$IFDEF FPC}
  Result := GetLoadErrorStr;
  {$ELSE}
  {$IFDEF MSWINDOWS}
  Result := SysErrorMessage(GLastError);
  {$ELSE}
  Result := UTF8ToString(dlerror);
  {$ENDIF}
  {$ENDIF}
end;

end.
