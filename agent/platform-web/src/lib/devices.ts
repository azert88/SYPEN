// Names and typical figures of the devices a customer can declare (the kinds come from configs/platform.yaml).
// The typical watts and hours only pre-fill the form; the customer's own numbers are what is stored.
export const DEVICE: Record<string, { name: string; w: number; h: number }> = {
  water_heater: { name: "Water heater", w: 2000, h: 2 }, air_conditioner: { name: "Air conditioner", w: 1500, h: 4 },
  heater: { name: "Electric heater", w: 2000, h: 3 }, fridge: { name: "Fridge", w: 150, h: 24 },
  washing_machine: { name: "Washing machine", w: 2000, h: 1 }, dishwasher: { name: "Dishwasher", w: 1800, h: 1 },
  oven: { name: "Oven", w: 2400, h: 0.5 }, ev_charger: { name: "Electric car charger", w: 7400, h: 1 },
  pump: { name: "Water pump", w: 750, h: 1 }, lighting: { name: "Lighting", w: 200, h: 5 },
  tv_computer: { name: "TV and computer", w: 250, h: 5 }, solar_pv: { name: "Solar panels", w: 3000, h: 0 },
  battery: { name: "Home battery", w: 3000, h: 0 }, other: { name: "Other", w: 500, h: 1 },
};
export const deviceName = (k: string) => DEVICE[k]?.name ?? k.replaceAll("_", " ");
export const kwhWeek = (w: number, h: number) => (w * h * 7) / 1000;
