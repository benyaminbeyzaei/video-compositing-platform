import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

// A labelled list of choices.
export function Pick(props: {
  label: string
  value: string | null
  options: { value: string; label: string }[]
  onChange: (value: string) => void
}) {
  return (
    <label className="flex min-w-48 flex-1 flex-col gap-1 text-sm text-muted-foreground">
      {props.label}
      <Select
        items={props.options}
        value={props.value}
        onValueChange={(v) => v && props.onChange(v as string)}
      >
        <SelectTrigger className="w-full text-foreground">
          <SelectValue placeholder="Nothing here yet" />
        </SelectTrigger>
        <SelectContent>
          {props.options.map((o) => (
            <SelectItem key={o.value} value={o.value}>
              {o.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </label>
  )
}
