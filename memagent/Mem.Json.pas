unit Mem.Json;

(* JSON for memagent, the same source under Free Pascal and Delphi.

   It keeps the shape of the fpjson subset memagent was written against (TJSONData,
   TJSONObject, TJSONArray, GetJSON, Get with a default, Find, Objects[], Arrays[],
   Strings[], Add, Extract, Delete, Clone, AsJSON, FormatJSON), so the call sites read
   the same as before, but it needs neither fpjson nor Delphi's System.JSON.

   Strings are the compiler's own string: UTF-8 bytes under FPC (AnsiString), UTF-16
   under Delphi (UnicodeString). \u escapes are decoded into that form, and text is
   written back unescaped beyond what JSON requires, so non-ASCII text round-trips
   unchanged.

   Differences from fpjson that callers may notice:
   - AsJSON is compact ({"a":1,"b":[1,2]}) and floats are written in the shortest form
     that reads back as the same Double (0.5, not 5.0000000000000000E-001);
   - adding a name an object already has replaces its value, the way a JSON reader
     keeps the last of two equal keys;
   - GetJSON raises EJSON on text after the value, and returns nil for empty input. *)

{$I memagent.inc}

interface

uses
  SysUtils, Classes, Generics.Collections;

type
  TJSONtype = (jtUnknown, jtNumber, jtString, jtBoolean, jtNull, jtArray, jtObject);

  EJSON = class(Exception);

  { a growing string; the RTL string builders differ between the compilers }
  TJSONText = class
  private
    FBuf: string;
    FLen: Integer;
  public
    procedure Add(const S: string);
    procedure AddChar(C: Char);
    function Text: string;
  end;

  TJSONData = class
  protected
    function GetCount: Integer; virtual;
    function GetItem(AIndex: Integer): TJSONData; virtual;
    function GetAsString: string; virtual;
    function GetAsInt64: Int64; virtual;
    function GetAsFloat: Double; virtual;
    function GetAsBoolean: Boolean; virtual;
    function GetAsInteger: Integer;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); virtual; abstract;
    procedure CantConvert(const ATo: string);
  public
    function JSONType: TJSONtype; virtual; abstract;
    function Clone: TJSONData; virtual; abstract;
    function IsNull: Boolean;
    { compact JSON }
    function AsJSON: string;
    { indented JSON, AIndent spaces a level }
    function FormatJSON(AIndent: Integer = 2): string;
    property Count: Integer read GetCount;
    property Items[AIndex: Integer]: TJSONData read GetItem; default;
    property AsString: string read GetAsString;
    property AsInteger: Integer read GetAsInteger;
    property AsInt64: Int64 read GetAsInt64;
    property AsFloat: Double read GetAsFloat;
    property AsBoolean: Boolean read GetAsBoolean;
  end;

  TJSONString = class(TJSONData)
  private
    FValue: string;
  protected
    function GetAsString: string; override;
    function GetAsInt64: Int64; override;
    function GetAsFloat: Double; override;
    function GetAsBoolean: Boolean; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create(const AValue: string);
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
  end;

  TJSONIntegerNumber = class(TJSONData)
  private
    FValue: Int64;
  protected
    function GetAsString: string; override;
    function GetAsInt64: Int64; override;
    function GetAsFloat: Double; override;
    function GetAsBoolean: Boolean; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create(AValue: Int64);
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
  end;

  TJSONFloatNumber = class(TJSONData)
  private
    FValue: Double;
  protected
    function GetAsString: string; override;
    function GetAsInt64: Int64; override;
    function GetAsFloat: Double; override;
    function GetAsBoolean: Boolean; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create(AValue: Double);
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
  end;

  TJSONBoolean = class(TJSONData)
  private
    FValue: Boolean;
  protected
    function GetAsString: string; override;
    function GetAsInt64: Int64; override;
    function GetAsFloat: Double; override;
    function GetAsBoolean: Boolean; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create(AValue: Boolean);
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
  end;

  TJSONNull = class(TJSONData)
  protected
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
  end;

  TJSONObject = class;

  TJSONArray = class(TJSONData)
  private
    FItems: TObjectList<TJSONData>;
    function GetObjects(AIndex: Integer): TJSONObject;
    function GetArrays(AIndex: Integer): TJSONArray;
    function GetStrings(AIndex: Integer): string;
  protected
    function GetCount: Integer; override;
    function GetItem(AIndex: Integer): TJSONData; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create; overload;
    { elements from values: strings, integers, floats, booleans, TJSONData (owned), nil (null) }
    constructor Create(const AElements: array of const); overload;
    destructor Destroy; override;
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
    function Add(AValue: TJSONData): Integer; overload;
    function Add(const AValue: string): Integer; overload;
    function Add(AValue: Integer): Integer; overload;
    function Add(AValue: Int64): Integer; overload;
    function Add(AValue: Double): Integer; overload;
    function Add(AValue: Boolean): Integer; overload;
    procedure Delete(AIndex: Integer);
    { removes the element without freeing it; the caller owns it }
    function Extract(AIndex: Integer): TJSONData;
    procedure Clear;
    property Objects[AIndex: Integer]: TJSONObject read GetObjects;
    property Arrays[AIndex: Integer]: TJSONArray read GetArrays;
    property Strings[AIndex: Integer]: string read GetStrings;
  end;

  TJSONObject = class(TJSONData)
  private
    FNames: TList<string>;
    FValues: TObjectList<TJSONData>;
    FIndex: TDictionary<string, Integer>;
    procedure Reindex;
    function GetNames(AIndex: Integer): string;
    function GetElements(const AName: string): TJSONData;
    function GetObjects(const AName: string): TJSONObject;
    function GetArrays(const AName: string): TJSONArray;
    function GetStrings(const AName: string): string;
  protected
    function GetCount: Integer; override;
    function GetItem(AIndex: Integer): TJSONData; override;
    procedure Write(ASb: TJSONText; AIndent, ALevel: Integer); override;
  public
    constructor Create; overload;
    { name/value pairs: 'name', value, 'name', value, ... }
    constructor Create(const AElements: array of const); overload;
    destructor Destroy; override;
    function JSONType: TJSONtype; override;
    function Clone: TJSONData; override;
    function IndexOfName(const AName: string): Integer;
    { the value under AName, or nil }
    function Find(const AName: string): TJSONData; overload;
    { the value under AName when it is of AType, or nil }
    function Find(const AName: string; AType: TJSONtype): TJSONData; overload;
    { the value under AName when it has that type, else ADefault }
    function Get(const AName: string; const ADefault: string): string; overload;
    function Get(const AName: string; ADefault: Integer): Integer; overload;
    function Get(const AName: string; ADefault: Int64): Int64; overload;
    function Get(const AName: string; ADefault: Double): Double; overload;
    function Get(const AName: string; ADefault: Boolean): Boolean; overload;
    function Add(const AName: string; AValue: TJSONData): Integer; overload;
    function Add(const AName: string; const AValue: string): Integer; overload;
    function Add(const AName: string; AValue: Integer): Integer; overload;
    function Add(const AName: string; AValue: Int64): Integer; overload;
    function Add(const AName: string; AValue: Double): Integer; overload;
    function Add(const AName: string; AValue: Boolean): Integer; overload;
    procedure Delete(AIndex: Integer); overload;
    procedure Delete(const AName: string); overload;
    { removes the value without freeing it; the caller owns it (nil when absent) }
    function Extract(AIndex: Integer): TJSONData; overload;
    function Extract(const AName: string): TJSONData; overload;
    procedure Clear;
    property Names[AIndex: Integer]: string read GetNames;
    { these raise EJSON when the name is absent or of another type }
    property Elements[const AName: string]: TJSONData read GetElements;
    property Objects[const AName: string]: TJSONObject read GetObjects;
    property Arrays[const AName: string]: TJSONArray read GetArrays;
    property Strings[const AName: string]: string read GetStrings;
  end;

{ parses AText; nil when it holds only whitespace; raises EJSON on bad JSON }
function GetJSON(const AText: string): TJSONData; overload;
{ the stream's remaining bytes, as UTF-8 }
function GetJSON(AStream: TStream): TJSONData; overload;
{ AValue as a JSON string literal, quotes included }
function JSONQuote(const AValue: string): string;
{ AValue escaped for a JSON string literal, without the quotes (fpjson's name) }
function StringToJSONString(const AValue: string; AStrict: Boolean = False): string;

implementation

var
  GFmt: TFormatSettings;

const
  HEX: array[0..15] of Char = ('0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f');

{ TJSONText }

procedure TJSONText.Add(const S: string);
var
  N: Integer;
begin
  N := Length(S);
  if N = 0 then
    Exit;
  if FLen + N > Length(FBuf) then
    SetLength(FBuf, 2 * (FLen + N) + 64);
  Move(S[1], FBuf[FLen + 1], N * SizeOf(Char));
  Inc(FLen, N);
end;

procedure TJSONText.AddChar(C: Char);
begin
  if FLen + 1 > Length(FBuf) then
    SetLength(FBuf, 2 * FLen + 64);
  Inc(FLen);
  FBuf[FLen] := C;
end;

function TJSONText.Text: string;
begin
  Result := Copy(FBuf, 1, FLen);
end;

function FloatText(AValue: Double): string;
var
  P: Integer;
  LBack: Double;
begin
  { the fewest digits that read back as the same Double (StrToFloat gives an
    Extended where that is wider, so the comparison goes through a Double) }
  for P := 15 to 17 do
  begin
    Result := FloatToStrF(AValue, ffGeneral, P, 0, GFmt);
    LBack := StrToFloat(Result, GFmt);
    if LBack = AValue then
      Break;
  end;
  { FloatToStrF writes 1E20 and 1E-5, which JSON allows; NaN and Inf it does not }
  if (Pos('N', UpperCase(Result)) > 0) or (Pos('INF', UpperCase(Result)) > 0) then
    Result := 'null';
end;

procedure WriteQuoted(ASb: TJSONText; const AValue: string);
var
  I: Integer;
  C: Char;
begin
  ASb.Add('"');
  for I := 1 to Length(AValue) do
  begin
    C := AValue[I];
    case C of
      '"': ASb.Add('\"');
      '\': ASb.Add('\\');
      #8: ASb.Add('\b');
      #9: ASb.Add('\t');
      #10: ASb.Add('\n');
      #12: ASb.Add('\f');
      #13: ASb.Add('\r');
      #0..#7, #11, #14..#31, #127:
        begin
          ASb.Add('\u00');
          ASb.AddChar(HEX[Ord(C) shr 4]);
          ASb.AddChar(HEX[Ord(C) and 15]);
        end;
    else
      ASb.AddChar(C);
    end;
  end;
  ASb.Add('"');
end;

function JSONQuote(const AValue: string): string;
var
  LSb: TJSONText;
begin
  LSb := TJSONText.Create;
  try
    WriteQuoted(LSb, AValue);
    Result := LSb.Text;
  finally
    LSb.Free;
  end;
end;

function StringToJSONString(const AValue: string; AStrict: Boolean): string;
begin
  Result := JSONQuote(AValue);
  Result := Copy(Result, 2, Length(Result) - 2);
  if AStrict then
    Result := StringReplace(Result, '/', '\/', [rfReplaceAll]);
end;

procedure NewLine(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  if AIndent <= 0 then
    Exit;
  ASb.Add(#10);
  ASb.Add(StringOfChar(' ', AIndent * ALevel));
end;

function FromConst(const AValue: TVarRec): TJSONData;
begin
  case AValue.VType of
    vtInteger: Result := TJSONIntegerNumber.Create(AValue.VInteger);
    vtInt64: Result := TJSONIntegerNumber.Create(AValue.VInt64^);
    vtBoolean: Result := TJSONBoolean.Create(AValue.VBoolean);
    vtExtended: Result := TJSONFloatNumber.Create(AValue.VExtended^);
    vtCurrency: Result := TJSONFloatNumber.Create(AValue.VCurrency^);
    vtChar: Result := TJSONString.Create(string(AValue.VChar));
    vtWideChar: Result := TJSONString.Create(string(AValue.VWideChar));
    vtString: Result := TJSONString.Create(string(AValue.VString^));
    vtPChar: Result := TJSONString.Create(string(AValue.VPChar));
    vtPWideChar: Result := TJSONString.Create(string(WideString(AValue.VPWideChar)));
    vtAnsiString: Result := TJSONString.Create(string(AnsiString(AValue.VAnsiString)));
    vtWideString: Result := TJSONString.Create(string(WideString(AValue.VWideString)));
    vtUnicodeString: Result := TJSONString.Create(string(UnicodeString(AValue.VUnicodeString)));
    vtObject:
      if AValue.VObject = nil then
        Result := TJSONNull.Create
      else if AValue.VObject is TJSONData then
        Result := TJSONData(AValue.VObject)
      else
        raise EJSON.CreateFmt('cannot store a %s in JSON', [AValue.VObject.ClassName]);
    vtPointer:
      if AValue.VPointer = nil then
        Result := TJSONNull.Create
      else
        raise EJSON.Create('cannot store a pointer in JSON');
  else
    raise EJSON.CreateFmt('cannot store value type %d in JSON', [AValue.VType]);
  end;
end;

{ TJSONData }

function TJSONData.GetCount: Integer;
begin
  Result := 0;
end;

function TJSONData.GetItem(AIndex: Integer): TJSONData;
begin
  raise EJSON.CreateFmt('a JSON %s has no items', [Copy(ClassName, 6, MaxInt)]);
end;

procedure TJSONData.CantConvert(const ATo: string);
begin
  raise EJSON.CreateFmt('cannot read a JSON %s as %s', [Copy(ClassName, 6, MaxInt), ATo]);
end;

function TJSONData.GetAsString: string;
begin
  CantConvert('a string');
  Result := '';
end;

function TJSONData.GetAsInt64: Int64;
begin
  CantConvert('an integer');
  Result := 0;
end;

function TJSONData.GetAsFloat: Double;
begin
  CantConvert('a number');
  Result := 0;
end;

function TJSONData.GetAsBoolean: Boolean;
begin
  CantConvert('a boolean');
  Result := False;
end;

function TJSONData.GetAsInteger: Integer;
begin
  Result := Integer(GetAsInt64);
end;

function TJSONData.IsNull: Boolean;
begin
  Result := JSONType = jtNull;
end;

function TJSONData.AsJSON: string;
begin
  Result := FormatJSON(0);
end;

function TJSONData.FormatJSON(AIndent: Integer): string;
var
  LSb: TJSONText;
begin
  LSb := TJSONText.Create;
  try
    Write(LSb, AIndent, 0);
    Result := LSb.Text;
  finally
    LSb.Free;
  end;
end;

{ TJSONString }

constructor TJSONString.Create(const AValue: string);
begin
  inherited Create;
  FValue := AValue;
end;

function TJSONString.JSONType: TJSONtype;
begin
  Result := jtString;
end;

function TJSONString.Clone: TJSONData;
begin
  Result := TJSONString.Create(FValue);
end;

function TJSONString.GetAsString: string;
begin
  Result := FValue;
end;

function TJSONString.GetAsInt64: Int64;
begin
  Result := StrToInt64(FValue);
end;

function TJSONString.GetAsFloat: Double;
begin
  Result := StrToFloat(FValue, GFmt);
end;

function TJSONString.GetAsBoolean: Boolean;
begin
  Result := StrToBool(FValue);
end;

procedure TJSONString.Write(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  WriteQuoted(ASb, FValue);
end;

{ TJSONIntegerNumber }

constructor TJSONIntegerNumber.Create(AValue: Int64);
begin
  inherited Create;
  FValue := AValue;
end;

function TJSONIntegerNumber.JSONType: TJSONtype;
begin
  Result := jtNumber;
end;

function TJSONIntegerNumber.Clone: TJSONData;
begin
  Result := TJSONIntegerNumber.Create(FValue);
end;

function TJSONIntegerNumber.GetAsString: string;
begin
  Result := IntToStr(FValue);
end;

function TJSONIntegerNumber.GetAsInt64: Int64;
begin
  Result := FValue;
end;

function TJSONIntegerNumber.GetAsFloat: Double;
begin
  Result := FValue;
end;

function TJSONIntegerNumber.GetAsBoolean: Boolean;
begin
  Result := FValue <> 0;
end;

procedure TJSONIntegerNumber.Write(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  ASb.Add(IntToStr(FValue));
end;

{ TJSONFloatNumber }

constructor TJSONFloatNumber.Create(AValue: Double);
begin
  inherited Create;
  FValue := AValue;
end;

function TJSONFloatNumber.JSONType: TJSONtype;
begin
  Result := jtNumber;
end;

function TJSONFloatNumber.Clone: TJSONData;
begin
  Result := TJSONFloatNumber.Create(FValue);
end;

function TJSONFloatNumber.GetAsString: string;
begin
  Result := FloatText(FValue);
end;

function TJSONFloatNumber.GetAsInt64: Int64;
begin
  Result := Round(FValue);
end;

function TJSONFloatNumber.GetAsFloat: Double;
begin
  Result := FValue;
end;

function TJSONFloatNumber.GetAsBoolean: Boolean;
begin
  Result := FValue <> 0;
end;

procedure TJSONFloatNumber.Write(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  ASb.Add(FloatText(FValue));
end;

{ TJSONBoolean }

constructor TJSONBoolean.Create(AValue: Boolean);
begin
  inherited Create;
  FValue := AValue;
end;

function TJSONBoolean.JSONType: TJSONtype;
begin
  Result := jtBoolean;
end;

function TJSONBoolean.Clone: TJSONData;
begin
  Result := TJSONBoolean.Create(FValue);
end;

function TJSONBoolean.GetAsString: string;
begin
  if FValue then
    Result := 'True'
  else
    Result := 'False';
end;

function TJSONBoolean.GetAsInt64: Int64;
begin
  Result := Ord(FValue);
end;

function TJSONBoolean.GetAsFloat: Double;
begin
  Result := Ord(FValue);
end;

function TJSONBoolean.GetAsBoolean: Boolean;
begin
  Result := FValue;
end;

procedure TJSONBoolean.Write(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  if FValue then
    ASb.Add('true')
  else
    ASb.Add('false');
end;

{ TJSONNull }

function TJSONNull.JSONType: TJSONtype;
begin
  Result := jtNull;
end;

function TJSONNull.Clone: TJSONData;
begin
  Result := TJSONNull.Create;
end;

procedure TJSONNull.Write(ASb: TJSONText; AIndent, ALevel: Integer);
begin
  ASb.Add('null');
end;

{ TJSONArray }

constructor TJSONArray.Create;
begin
  inherited Create;
  FItems := TObjectList<TJSONData>.Create(True);
end;

constructor TJSONArray.Create(const AElements: array of const);
var
  I: Integer;
begin
  Create;
  for I := 0 to High(AElements) do
    FItems.Add(FromConst(AElements[I]));
end;

destructor TJSONArray.Destroy;
begin
  FItems.Free;
  inherited Destroy;
end;

function TJSONArray.JSONType: TJSONtype;
begin
  Result := jtArray;
end;

function TJSONArray.Clone: TJSONData;
var
  LArr: TJSONArray;
  I: Integer;
begin
  LArr := TJSONArray.Create;
  for I := 0 to FItems.Count - 1 do
    LArr.FItems.Add(FItems[I].Clone);
  Result := LArr;
end;

function TJSONArray.GetCount: Integer;
begin
  Result := FItems.Count;
end;

function TJSONArray.GetItem(AIndex: Integer): TJSONData;
begin
  Result := FItems[AIndex];
end;

function TJSONArray.GetObjects(AIndex: Integer): TJSONObject;
begin
  Result := GetItem(AIndex) as TJSONObject;
end;

function TJSONArray.GetArrays(AIndex: Integer): TJSONArray;
begin
  Result := GetItem(AIndex) as TJSONArray;
end;

function TJSONArray.GetStrings(AIndex: Integer): string;
begin
  Result := GetItem(AIndex).AsString;
end;

function TJSONArray.Add(AValue: TJSONData): Integer;
begin
  if AValue = nil then
    AValue := TJSONNull.Create;
  Result := FItems.Add(AValue);
end;

function TJSONArray.Add(const AValue: string): Integer;
begin
  Result := Add(TJSONString.Create(AValue));
end;

function TJSONArray.Add(AValue: Integer): Integer;
begin
  Result := Add(TJSONIntegerNumber.Create(AValue));
end;

function TJSONArray.Add(AValue: Int64): Integer;
begin
  Result := Add(TJSONIntegerNumber.Create(AValue));
end;

function TJSONArray.Add(AValue: Double): Integer;
begin
  Result := Add(TJSONFloatNumber.Create(AValue));
end;

function TJSONArray.Add(AValue: Boolean): Integer;
begin
  Result := Add(TJSONBoolean.Create(AValue));
end;

procedure TJSONArray.Delete(AIndex: Integer);
begin
  FItems.Delete(AIndex);
end;

function TJSONArray.Extract(AIndex: Integer): TJSONData;
begin
  Result := FItems[AIndex];
  FItems.OwnsObjects := False;
  try
    FItems.Delete(AIndex);
  finally
    FItems.OwnsObjects := True;
  end;
end;

procedure TJSONArray.Clear;
begin
  FItems.Clear;
end;

procedure TJSONArray.Write(ASb: TJSONText; AIndent, ALevel: Integer);
var
  I: Integer;
begin
  ASb.Add('[');
  for I := 0 to FItems.Count - 1 do
  begin
    if I > 0 then
      ASb.Add(',');
    NewLine(ASb, AIndent, ALevel + 1);
    FItems[I].Write(ASb, AIndent, ALevel + 1);
  end;
  if FItems.Count > 0 then
    NewLine(ASb, AIndent, ALevel);
  ASb.Add(']');
end;

{ TJSONObject }

constructor TJSONObject.Create;
begin
  inherited Create;
  FNames := TList<string>.Create;
  FValues := TObjectList<TJSONData>.Create(True);
  FIndex := TDictionary<string, Integer>.Create;
end;

constructor TJSONObject.Create(const AElements: array of const);
var
  I: Integer;
  LName: string;
begin
  Create;
  if Odd(Length(AElements)) then
    raise EJSON.Create('TJSONObject.Create needs name/value pairs');
  I := 0;
  while I < High(AElements) do
  begin
    case AElements[I].VType of
      vtAnsiString: LName := string(AnsiString(AElements[I].VAnsiString));
      vtUnicodeString: LName := string(UnicodeString(AElements[I].VUnicodeString));
      vtWideString: LName := string(WideString(AElements[I].VWideString));
      vtString: LName := string(AElements[I].VString^);
      vtChar: LName := string(AElements[I].VChar);
      vtWideChar: LName := string(AElements[I].VWideChar);
      vtPChar: LName := string(AElements[I].VPChar);
      vtPWideChar: LName := string(WideString(AElements[I].VPWideChar));
    else
      raise EJSON.CreateFmt('TJSONObject.Create: element %d is not a name', [I]);
    end;
    Add(LName, FromConst(AElements[I + 1]));
    Inc(I, 2);
  end;
end;

destructor TJSONObject.Destroy;
begin
  FIndex.Free;
  FValues.Free;
  FNames.Free;
  inherited Destroy;
end;

function TJSONObject.JSONType: TJSONtype;
begin
  Result := jtObject;
end;

function TJSONObject.Clone: TJSONData;
var
  LObj: TJSONObject;
  I: Integer;
begin
  LObj := TJSONObject.Create;
  for I := 0 to FNames.Count - 1 do
    LObj.Add(FNames[I], FValues[I].Clone);
  Result := LObj;
end;

procedure TJSONObject.Reindex;
var
  I: Integer;
begin
  FIndex.Clear;
  for I := 0 to FNames.Count - 1 do
    FIndex.AddOrSetValue(FNames[I], I);
end;

function TJSONObject.GetCount: Integer;
begin
  Result := FNames.Count;
end;

function TJSONObject.GetItem(AIndex: Integer): TJSONData;
begin
  Result := FValues[AIndex];
end;

function TJSONObject.GetNames(AIndex: Integer): string;
begin
  Result := FNames[AIndex];
end;

function TJSONObject.IndexOfName(const AName: string): Integer;
begin
  if not FIndex.TryGetValue(AName, Result) then
    Result := -1;
end;

function TJSONObject.Find(const AName: string): TJSONData;
var
  I: Integer;
begin
  I := IndexOfName(AName);
  if I < 0 then
    Result := nil
  else
    Result := FValues[I];
end;

function TJSONObject.Find(const AName: string; AType: TJSONtype): TJSONData;
begin
  Result := Find(AName);
  if (Result <> nil) and (Result.JSONType <> AType) then
    Result := nil;
end;

function TJSONObject.GetElements(const AName: string): TJSONData;
begin
  Result := Find(AName);
  if Result = nil then
    raise EJSON.CreateFmt('no JSON value named "%s"', [AName]);
end;

function TJSONObject.GetObjects(const AName: string): TJSONObject;
var
  D: TJSONData;
begin
  D := GetElements(AName);
  if not (D is TJSONObject) then
    raise EJSON.CreateFmt('JSON value "%s" is not an object', [AName]);
  Result := TJSONObject(D);
end;

function TJSONObject.GetArrays(const AName: string): TJSONArray;
var
  D: TJSONData;
begin
  D := GetElements(AName);
  if not (D is TJSONArray) then
    raise EJSON.CreateFmt('JSON value "%s" is not an array', [AName]);
  Result := TJSONArray(D);
end;

function TJSONObject.GetStrings(const AName: string): string;
begin
  Result := GetElements(AName).AsString;
end;

function TJSONObject.Get(const AName: string; const ADefault: string): string;
var
  D: TJSONData;
begin
  D := Find(AName, jtString);
  if D = nil then
    Result := ADefault
  else
    Result := D.AsString;
end;

function TJSONObject.Get(const AName: string; ADefault: Integer): Integer;
var
  D: TJSONData;
begin
  D := Find(AName, jtNumber);
  if D = nil then
    Result := ADefault
  else
    Result := D.AsInteger;
end;

function TJSONObject.Get(const AName: string; ADefault: Int64): Int64;
var
  D: TJSONData;
begin
  D := Find(AName, jtNumber);
  if D = nil then
    Result := ADefault
  else
    Result := D.AsInt64;
end;

function TJSONObject.Get(const AName: string; ADefault: Double): Double;
var
  D: TJSONData;
begin
  D := Find(AName, jtNumber);
  if D = nil then
    Result := ADefault
  else
    Result := D.AsFloat;
end;

function TJSONObject.Get(const AName: string; ADefault: Boolean): Boolean;
var
  D: TJSONData;
begin
  D := Find(AName, jtBoolean);
  if D = nil then
    Result := ADefault
  else
    Result := D.AsBoolean;
end;

function TJSONObject.Add(const AName: string; AValue: TJSONData): Integer;
begin
  if AValue = nil then
    AValue := TJSONNull.Create;
  Result := IndexOfName(AName);
  if Result >= 0 then
    FValues[Result] := AValue   { frees the old value }
  else
  begin
    Result := FNames.Add(AName);
    FValues.Add(AValue);
    FIndex.Add(AName, Result);
  end;
end;

function TJSONObject.Add(const AName: string; const AValue: string): Integer;
begin
  Result := Add(AName, TJSONString.Create(AValue));
end;

function TJSONObject.Add(const AName: string; AValue: Integer): Integer;
begin
  Result := Add(AName, TJSONIntegerNumber.Create(AValue));
end;

function TJSONObject.Add(const AName: string; AValue: Int64): Integer;
begin
  Result := Add(AName, TJSONIntegerNumber.Create(AValue));
end;

function TJSONObject.Add(const AName: string; AValue: Double): Integer;
begin
  Result := Add(AName, TJSONFloatNumber.Create(AValue));
end;

function TJSONObject.Add(const AName: string; AValue: Boolean): Integer;
begin
  Result := Add(AName, TJSONBoolean.Create(AValue));
end;

procedure TJSONObject.Delete(AIndex: Integer);
begin
  FNames.Delete(AIndex);
  FValues.Delete(AIndex);
  Reindex;
end;

procedure TJSONObject.Delete(const AName: string);
var
  I: Integer;
begin
  I := IndexOfName(AName);
  if I >= 0 then
    Delete(I);
end;

function TJSONObject.Extract(AIndex: Integer): TJSONData;
begin
  Result := FValues[AIndex];
  FValues.OwnsObjects := False;
  try
    FValues.Delete(AIndex);
  finally
    FValues.OwnsObjects := True;
  end;
  FNames.Delete(AIndex);
  Reindex;
end;

function TJSONObject.Extract(const AName: string): TJSONData;
var
  I: Integer;
begin
  I := IndexOfName(AName);
  if I < 0 then
    Result := nil
  else
    Result := Extract(I);
end;

procedure TJSONObject.Clear;
begin
  FNames.Clear;
  FValues.Clear;
  FIndex.Clear;
end;

procedure TJSONObject.Write(ASb: TJSONText; AIndent, ALevel: Integer);
var
  I: Integer;
begin
  ASb.Add('{');
  for I := 0 to FNames.Count - 1 do
  begin
    if I > 0 then
      ASb.Add(',');
    NewLine(ASb, AIndent, ALevel + 1);
    WriteQuoted(ASb, FNames[I]);
    if AIndent > 0 then
      ASb.Add(': ')
    else
      ASb.Add(':');
    FValues[I].Write(ASb, AIndent, ALevel + 1);
  end;
  if FNames.Count > 0 then
    NewLine(ASb, AIndent, ALevel);
  ASb.Add('}');
end;

{ the parser }

type
  TParser = record
    S: string;
    P, N: Integer;
    procedure Fail(const AWhat: string);
    procedure SkipSpace;
    function Value(ADepth: Integer): TJSONData;
    function Str: string;
    function Num: TJSONData;
    procedure Word(const AWord: string);
  end;

procedure TParser.Fail(const AWhat: string);
begin
  raise EJSON.CreateFmt('JSON: %s at offset %d', [AWhat, P]);
end;

procedure TParser.SkipSpace;
begin
  while (P <= N) and ((S[P] = ' ') or (S[P] = #9) or (S[P] = #10) or (S[P] = #13)) do
    Inc(P);
end;

procedure TParser.Word(const AWord: string);
begin
  if Copy(S, P, Length(AWord)) <> AWord then
    Fail('unexpected text');
  Inc(P, Length(AWord));
end;

{ appends code point ACode in the string's own encoding }
procedure AppendCode(ASb: TJSONText; ACode: Cardinal);
begin
  {$IFDEF UNICODE}
  if ACode >= $10000 then
  begin
    Dec(ACode, $10000);
    ASb.AddChar(Char($D800 + (ACode shr 10)));
    ASb.AddChar(Char($DC00 + (ACode and $3FF)));
  end
  else
    ASb.AddChar(Char(ACode));
  {$ELSE}
  if ACode < $80 then
    ASb.AddChar(Char(ACode))
  else if ACode < $800 then
  begin
    ASb.AddChar(Char($C0 or (ACode shr 6)));
    ASb.AddChar(Char($80 or (ACode and $3F)));
  end
  else if ACode < $10000 then
  begin
    ASb.AddChar(Char($E0 or (ACode shr 12)));
    ASb.AddChar(Char($80 or ((ACode shr 6) and $3F)));
    ASb.AddChar(Char($80 or (ACode and $3F)));
  end
  else
  begin
    ASb.AddChar(Char($F0 or (ACode shr 18)));
    ASb.AddChar(Char($80 or ((ACode shr 12) and $3F)));
    ASb.AddChar(Char($80 or ((ACode shr 6) and $3F)));
    ASb.AddChar(Char($80 or (ACode and $3F)));
  end;
  {$ENDIF}
end;

function TParser.Str: string;
var
  LSb: TJSONText;
  LStart: Integer;
  C: Char;

  function Hex4: Cardinal;
  var
    I: Integer;
    D: Char;
  begin
    Result := 0;
    if P + 3 > N then
      Fail('short \u escape');
    for I := 0 to 3 do
    begin
      D := S[P + I];
      case D of
        '0'..'9': Result := Result * 16 + Cardinal(Ord(D) - Ord('0'));
        'a'..'f': Result := Result * 16 + Cardinal(Ord(D) - Ord('a') + 10);
        'A'..'F': Result := Result * 16 + Cardinal(Ord(D) - Ord('A') + 10);
      else
        Fail('bad \u escape');
      end;
    end;
    Inc(P, 4);
  end;

var
  LCode, LLow: Cardinal;
begin
  Inc(P);   { the opening quote }
  LSb := TJSONText.Create;
  try
    while True do
    begin
      LStart := P;
      while (P <= N) and (S[P] <> '"') and (S[P] <> '\') do
        Inc(P);
      if P > LStart then
        LSb.Add(Copy(S, LStart, P - LStart));
      if P > N then
        Fail('unterminated string');
      if S[P] = '"' then
      begin
        Inc(P);
        Break;
      end;
      Inc(P);   { the backslash }
      if P > N then
        Fail('unterminated string');
      C := S[P];
      Inc(P);
      case C of
        '"', '\', '/': LSb.AddChar(C);
        'b': LSb.Add(#8);
        'f': LSb.Add(#12);
        'n': LSb.Add(#10);
        'r': LSb.Add(#13);
        't': LSb.Add(#9);
        'u':
          begin
            LCode := Hex4;
            if (LCode >= $D800) and (LCode <= $DBFF) and (P + 5 <= N) and (S[P] = '\') and (S[P + 1] = 'u') then
            begin
              Inc(P, 2);
              LLow := Hex4;
              if (LLow >= $DC00) and (LLow <= $DFFF) then
                LCode := $10000 + ((LCode - $D800) shl 10) + (LLow - $DC00)
              else
              begin
                AppendCode(LSb, $FFFD);
                LCode := LLow;
              end;
            end;
            if (LCode >= $D800) and (LCode <= $DFFF) then
              LCode := $FFFD;   { a lone surrogate }
            AppendCode(LSb, LCode);
          end;
      else
        Fail('bad escape');
      end;
    end;
    Result := LSb.Text;
  finally
    LSb.Free;
  end;
end;

function TParser.Num: TJSONData;
var
  LStart: Integer;
  LFloat: Boolean;
  LText: string;
  LInt: Int64;
  LCode: Integer;
  LVal: Double;
begin
  LStart := P;
  LFloat := False;
  if (P <= N) and (S[P] = '-') then
    Inc(P);
  while P <= N do
  begin
    case S[P] of
      '0'..'9': ;
      '.', 'e', 'E', '+', '-': LFloat := True;
    else
      Break;
    end;
    Inc(P);
  end;
  LText := Copy(S, LStart, P - LStart);
  if (LText = '') or (LText = '-') then
    Fail('bad number');
  if not LFloat then
  begin
    Val(LText, LInt, LCode);
    if LCode = 0 then
      Exit(TJSONIntegerNumber.Create(LInt));
  end;
  if not TryStrToFloat(LText, LVal, GFmt) then
    Fail('bad number "' + LText + '"');
  Result := TJSONFloatNumber.Create(LVal);
end;

function TParser.Value(ADepth: Integer): TJSONData;
var
  LObj: TJSONObject;
  LArr: TJSONArray;
  LName: string;
begin
  if ADepth > 512 then
    Fail('nesting too deep');
  SkipSpace;
  if P > N then
    Fail('unexpected end');
  case S[P] of
    '{':
      begin
        Inc(P);
        LObj := TJSONObject.Create;
        try
          SkipSpace;
          if (P <= N) and (S[P] = '}') then
            Inc(P)
          else
            while True do
            begin
              SkipSpace;
              if (P > N) or (S[P] <> '"') then
                Fail('expected a name');
              LName := Str;
              SkipSpace;
              if (P > N) or (S[P] <> ':') then
                Fail('expected ":"');
              Inc(P);
              LObj.Add(LName, Value(ADepth + 1));
              SkipSpace;
              if P > N then
                Fail('unterminated object');
              if S[P] = ',' then
                Inc(P)
              else if S[P] = '}' then
              begin
                Inc(P);
                Break;
              end
              else
                Fail('expected "," or "}"');
            end;
        except
          LObj.Free;
          raise;
        end;
        Result := LObj;
      end;
    '[':
      begin
        Inc(P);
        LArr := TJSONArray.Create;
        try
          SkipSpace;
          if (P <= N) and (S[P] = ']') then
            Inc(P)
          else
            while True do
            begin
              LArr.Add(Value(ADepth + 1));
              SkipSpace;
              if P > N then
                Fail('unterminated array');
              if S[P] = ',' then
                Inc(P)
              else if S[P] = ']' then
              begin
                Inc(P);
                Break;
              end
              else
                Fail('expected "," or "]"');
            end;
        except
          LArr.Free;
          raise;
        end;
        Result := LArr;
      end;
    '"': Result := TJSONString.Create(Str);
    't':
      begin
        Word('true');
        Result := TJSONBoolean.Create(True);
      end;
    'f':
      begin
        Word('false');
        Result := TJSONBoolean.Create(False);
      end;
    'n':
      begin
        Word('null');
        Result := TJSONNull.Create;
      end;
    '-', '0'..'9': Result := Num;
  else
    Fail('unexpected character');
    Result := nil;
  end;
end;

function GetJSON(const AText: string): TJSONData;
var
  LP: TParser;
begin
  LP.S := AText;
  LP.P := 1;
  LP.N := Length(AText);
  { a UTF-8 byte order mark }
  {$IFDEF UNICODE}
  if (LP.N > 0) and (LP.S[1] = #$FEFF) then
    LP.P := 2;
  {$ELSE}
  if Copy(LP.S, 1, 3) = #$EF#$BB#$BF then
    LP.P := 4;
  {$ENDIF}
  LP.SkipSpace;
  if LP.P > LP.N then
    Exit(nil);
  Result := LP.Value(0);
  LP.SkipSpace;
  if LP.P <= LP.N then
  begin
    Result.Free;
    LP.Fail('text after the value');
  end;
end;

function GetJSON(AStream: TStream): TJSONData;
var
  LBytes: TBytes;
  LText: string;
begin
  SetLength(LBytes, AStream.Size - AStream.Position);
  if Length(LBytes) > 0 then
    AStream.ReadBuffer(LBytes[0], Length(LBytes));
  {$IFDEF UNICODE}
  LText := TEncoding.UTF8.GetString(LBytes);
  {$ELSE}
  SetLength(LText, Length(LBytes));
  if Length(LBytes) > 0 then
    Move(LBytes[0], LText[1], Length(LBytes));
  {$ENDIF}
  Result := GetJSON(LText);
end;

initialization
  GFmt := FormatSettings;
  GFmt.DecimalSeparator := '.';
  GFmt.ThousandSeparator := ',';
end.
